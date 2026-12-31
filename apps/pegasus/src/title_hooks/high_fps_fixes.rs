//! Phase 5A High-FPS Title Survival Fixes (`game_scarlett_master.exe`).
//!
//! Clean-room, byte-verified runtime fixes preventing timing, timeout, GPU barrier,
//! and hash-table termination failures when running above the retail 30 FPS console
//! target (60–240+ FPS):
//!
//! - **`fix_save_wait` (`PEGASUS_FIX_SAVE_WAIT`)**: Replaces the raw per-frame
//!   counter (`[+0x0ABB_EF44]`) feeding `ExternalAllocHandle::Request` (`+0x0142_0E90`)
//!   and `ExternalAllocHandle::HasTimedOut` (`+0x0259_67D0`) with a monotonic
//!   30-Hz-clamped virtual frame clock (`1` tick per `33.333 ms`, hitch-capped).
//!   Prevents retail's 100-frame timeout from shrinking from `3.33 s` to `0.83 s`
//!   at 120 FPS (or `0.42 s` at 240 FPS) and aborting saves/photos/captures.
//! - **`fix_detail_points` (`PEGASUS_FIX_DETAIL_POINTS`)**: Clean-room camera-aware
//!   256-float stack-buffer clamper (`max_points = 256 / active_cameras`) and
//!   fail-closed retail site verifier. Parked fail-closed (`0` bytes patched)
//!   until its retail site RVA is positively isolated and byte-verified in
//!   `game_scarlett_master.exe` — never patches unverified addresses.
//! - **`fix_exposure_wait` (`PEGASUS_FIX_EXPOSURE_WAIT`)**: Retargets the `clear`
//!   (`+0x0146_9811`) and `count` (`+0x0146_9E88`) `grcContext::Dispatch` calls inside
//!   RAGE's 3-dispatch brightness histogram (`clear -> count -> average`) to inject
//!   an all-UAV `ID3D12GraphicsCommandList::ResourceBarrier` (`vtable[+0xD0]`) after
//!   each stage, permanently eliminating histogram race flicker.
//! - **`fix_draw_search` (`PEGASUS_FIX_DRAW_SEARCH`)**: Replaces the missing empty-slot
//!   termination probe at `+0x050E_B9D1` inside the draw-data Swiss-table lookup
//!   (`+0x050E_B750`) with a 47-byte PIC `call_stub` executing `vpsignb` (`0x80`
//!   empty-sentinel test that skips `0xFE` tombstones) and cleanly jumping to the
//!   function epilogue (`+0x050E_B910`) on not-found, plus an entry detour guarding
//!   zero/uninitialized group tables (`+0x0876_FC48`, `+0x0876_FC50`).
//! - **`fix_script_time` (`PEGASUS_FIX_SCRIPT_TIME`)**: Hooks `scrProgram::Link`
//!   (`+0x03E0_9470`), `scrProgram::~scrProgram` (`+0x0197_CB90`), and
//!   `fwTimer::Update` (`+0x0222_64D0`, live timestep `+0x0ABB_EF4C`) with RAGE's
//!   verified retail VM opcode (`* 0x3315` / `* 0x843D`) and operand (`* 0x65 ^ key`)
//!   codec so byte-verified 30-FPS `.ysc` frame-count pushes are redirected through
//!   `OP 0x1C7` (`LOAD_STATIC_U32`) to dynamically frame-scaled static slots.
//!
//! Disable all five via `PEGASUS_HIGH_FPS_FIXES=0`, or individually via
//! `PEGASUS_FIX_{SAVE_WAIT,DETAIL_POINTS,EXPOSURE_WAIT,DRAW_SEARCH,SCRIPT_TIME}=0`.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use pegasus_game::hooks::{CallSite, Function};

use crate::title_mem::{TitleImage, TrampolineSlot, unpoison_mutex};

// === Verified Retail RVAs & Exact Anchors (`game_scarlett_master.exe`) ===

// (a) fix_save_wait
const EXT_ALLOC_REQUEST_FN: Function = Function {
    rva: 0x0142_0E90,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
    ],
    rip_fixups: &[],
};
const EXT_ALLOC_REQUEST_ANCHOR_RVA: usize = 0x0142_0EEB;
const EXT_ALLOC_REQUEST_ANCHOR: [u8; 16] = [
    0x8B, 0x05, 0x53, 0xE0, 0x79, 0x09, 0x01, 0xE8, 0x85, 0xED, 0x0F, 0x44, 0xC5, 0x89, 0x46, 0x04,
];

const EXT_ALLOC_HAS_TIMED_OUT_FN: Function = Function {
    rva: 0x0259_67D0,
    // Strictly branch-free 5-byte prologue (`push rsi; sub rsp, 0x20`) so `detour`'s
    // trampoline never executes an unrelocated `je rel8` (`74 23` at +0x0259_67D9).
    entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
    rip_fixups: &[],
};
const EXT_ALLOC_HAS_TIMED_OUT_HEAD_ANCHOR: [u8; 11] = [
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x83, 0x79, 0x04, 0x00, 0x74, 0x23,
];
const EXT_ALLOC_HAS_TIMED_OUT_ANCHOR_RVA: usize = 0x0259_67E7;
const EXT_ALLOC_HAS_TIMED_OUT_ANCHOR: [u8; 18] = [
    0x8B, 0x05, 0x57, 0x87, 0x62, 0x08, 0x3B, 0x46, 0x04, 0x76, 0x0C, 0x48, 0x89, 0xF1, 0xE8, 0x46,
    0x31, 0x12,
];

const EXT_ALLOC_IS_LOADED_RVA: usize = 0x0553_47E0;
const EXT_ALLOC_IS_LOADED_ANCHOR: [u8; 5] = [0xE9, 0x2B, 0x64, 0x94, 0xFF];
const EXT_ALLOC_CANCEL_RVA: usize = 0x006B_9940;
const EXT_ALLOC_CANCEL_ANCHOR: [u8; 12] = [
    0xC7, 0x41, 0x04, 0x00, 0x00, 0x00, 0x00, 0xE9, 0xE4, 0x62, 0x93, 0x04,
];

// (c) fix_exposure_wait
const AVG_LUM_CLEAR_ANCHOR_RVA: usize = 0x0146_9806;
const AVG_LUM_CLEAR_ANCHOR: [u8; 11] = [
    0x41, 0xC6, 0x86, 0xA4, 0x21, 0x01, 0x00, 0x01, 0xC5, 0xF8, 0x77,
];
const AVG_LUM_CLEAR_CALL: CallSite = CallSite {
    rva: 0x0146_9811,
    bytes: [0xE8, 0x0A, 0xD2, 0xBE, 0xFE],
};
const AVG_LUM_COUNT_ANCHOR_RVA: usize = 0x0146_9E81;
const AVG_LUM_COUNT_ANCHOR: [u8; 7] = [0xC6, 0x87, 0xA4, 0x21, 0x01, 0x00, 0x01];
const AVG_LUM_COUNT_CALL: CallSite = CallSite {
    rva: 0x0146_9E88,
    bytes: [0xE8, 0x93, 0xCB, 0xBE, 0xFE],
};
const AVG_LUM_AVG_CALL_RVA: usize = 0x0146_A53F;
const AVG_LUM_AVG_CALL_BYTES: [u8; 5] = [0xE8, 0xDC, 0xC4, 0xBE, 0xFE];

const GRC_CONTEXT_DISPATCH_RVA: usize = 0x0005_6A20;
const GRC_CONTEXT_DISPATCH_ANCHOR_RVA: usize = 0x0005_6A30;
const GRC_CONTEXT_DISPATCH_ANCHOR: [u8; 12] = [
    0x4C, 0x8B, 0xB1, 0xC8, 0x27, 0x01, 0x00, 0x44, 0x89, 0xCE, 0x44, 0x89,
];
const GRC_CTX_CMDLIST_OFFSET: usize = 0x1_27C8;
const CMDLIST_RESOURCE_BARRIER_VTABLE_OFFSET: usize = 0xD0;

// (d) fix_draw_search
const DRAW_SEARCH_FN: Function = Function {
    rva: 0x050E_B750,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x28,
    ],
    rip_fixups: &[],
};
const DRAW_SEARCH_LOOP_ANCHOR_RVA: usize = 0x050E_B80F;
const DRAW_SEARCH_LOOP_ANCHOR: [u8; 24] = [
    0x44, 0x21, 0xD0, 0x48, 0x8D, 0x1C, 0xC0, 0x48, 0xC1, 0xE3, 0x04, 0xC5, 0xF9, 0x74, 0x0C, 0x1A,
    0xC5, 0x79, 0xD7, 0xD9, 0x45, 0x85, 0xDB, 0x0F,
];
const DRAW_SEARCH_EPILOGUE_RVA: usize = 0x050E_B910;
const DRAW_SEARCH_EPILOGUE_ANCHOR: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F,
    0xC3,
];
const DRAW_SEARCH_INC_JMP_RVA: usize = 0x050E_B9D1;
const DRAW_SEARCH_INC_JMP_BYTES: [u8; 7] = [0xFF, 0xC0, 0xE9, 0x37, 0xFE, 0xFF, 0xFF];
const DRAW_SEARCH_GROUP_COUNT_RVA: usize = 0x0876_FC48;
const DRAW_SEARCH_TABLE_PTR_RVA: usize = 0x0876_FC50;

// (e) fix_script_time
const SCR_PROGRAM_LINK_FN: Function = Function {
    rva: 0x03E0_9470,
    entry: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x66, 0x83, 0x79, 0x18, 0x6F,
    ],
    rip_fixups: &[],
};
const SCR_PROGRAM_LINK_STAT_ANCHOR_RVA: usize = 0x03E0_9589;
const SCR_PROGRAM_LINK_STAT_ANCHOR: [u8; 22] = [
    0x8B, 0x96, 0x28, 0x01, 0x00, 0x00, 0x48, 0x85, 0xD2, 0x74, 0x23, 0x8B, 0x8E, 0x2C, 0x01, 0x00,
    0x00, 0xE8, 0xA1, 0x2B, 0xF9, 0x00,
];

const SCR_PROGRAM_DTOR_FN: Function = Function {
    rva: 0x0197_CB90,
    entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28],
    rip_fixups: &[],
};
const SCR_PROGRAM_DTOR_ANCHOR_RVA: usize = 0x0197_CB90;
const SCR_PROGRAM_DTOR_ANCHOR: [u8; 16] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8D, 0x05, 0x6B, 0x31, 0xBD, 0x04, 0x48, 0x89, 0xCE,
];

const FW_TIMER_UPDATE_FN: Function = Function {
    rva: 0x0222_64D0,
    entry: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x70, 0xC5, 0x78, 0x29, 0x4C, 0x24, 0x60,
    ],
    rip_fixups: &[],
};
const FW_TIMER_TICK_TS_ANCHOR_RVA: usize = 0x0222_60E0;
const FW_TIMER_TICK_TS_ANCHOR: [u8; 16] = [
    0x18, 0xC5, 0xFA, 0x59, 0xCA, 0xC5, 0xFA, 0x11, 0x41, 0x0C, 0xC4, 0xE1, 0xFA, 0x2C, 0xD1, 0xC5,
];
const FW_TIMER_TIMESTEP_SEC_RVA: usize = 0x0ABB_EF4C;

// Verified `scrProgram` field offsets (`0x143E091C0`, `0x143E09470`, `0x143E09AB0`, `0x14197CB90`).
const SCR_PROG_NAME_HASH_OFF: usize = 0x10;
const SCR_PROG_VERSION_OFF: usize = 0x18;
const SCR_PROG_CODE_PTR_OFF: usize = 0xE8;
const SCR_PROG_FLAGS_OFF: usize = 0x111;
const SCR_PROG_STATIC_SIZE_OFF: usize = 0x128;
const SCR_PROG_STATIC_ALIGN_OFF: usize = 0x12C;
const SCR_PROG_STATIC_PTR_OFF: usize = 0x158;
const SCR_PROG_VERSION_RETAIL: u16 = 0x6F;
/// Conservative upper bound on any single `.ysc` script bytecode offset (`16 MiB`).
const SCR_PROG_MAX_CODE_OFFSET: usize = 16 * 1024 * 1024;

// Verified RAGE Script VM opcode/operand cipher constants (`0x143DE2550`, `0x143E09AB0`).
#[cfg(test)]
const SCR_OP_DECODE_MUL: u16 = 0x3315;
const SCR_OP_ENCODE_MUL: u16 = 0x843D;
const SCR_ARG_ENCODE_MUL: u8 = 0x65;
#[cfg(test)]
const SCR_ARG_DECODE_MUL: u8 = 0x6D;
const SCR_ARG_XOR_KEY: [u8; 12] = [
    0x85, 0x94, 0xA7, 0xB6, 0xC1, 0xD0, 0xE3, 0xF2, 0x0D, 0x1C, 0x2F, 0x3E,
];
/// `LOAD_STATIC_U32(mod_idx: u8, byte_offset: u32)` (7 bytes total).
pub(crate) const SCR_OP_LOAD_STATIC_U32: u16 = 0x01C7;
/// `NOP` (2 bytes total).
pub(crate) const SCR_OP_NOP: u16 = 0x0203;

/// Maximum stack-buffer float capacity for per-object extra detail points.
pub const DETAIL_POINTS_STACK_FLOATS: usize = 256;

/// 30-Hz virtual tick period in nanoseconds (`1_000_000_000 / 30`).
const VIRTUAL_30HZ_TICK_NS: u64 = 33_333_333;

/// Control byte marking a never-occupied Swiss-table slot (terminates probing).
#[cfg(test)]
pub(crate) const SWISS_CTRL_EMPTY: u8 = 0x80;
/// Control byte marking a deleted Swiss-table slot (probing MUST continue past it).
#[cfg(test)]
pub(crate) const SWISS_CTRL_DELETED: u8 = 0xFE;

/// Position-independent 47-byte x86-64 stub for `+0x050E_B9D1` (`fix_draw_search`).
///
/// Replaces 7 retail bytes `FF C0 E9 37 FE FF FF` (`inc eax; jmp 0x1450EB80F`).
/// On entry `[rsp] == 0x1450EB9D6` (`site + 5`), `eax` holds the current masked
/// group index (zero-extended in `rax`), and `rdx` holds `table_ptr`.
///
/// Uses `vpsignb xmm1, xmm1, xmm1` so bit 7 stays `1` strictly for `0x80` (`-128`),
/// skipping `0xFE` tombstones (`-2 -> +2`) and `0xFF` (`-1 -> +1`):
/// - Empty slot (`0x80`) found -> rewrites `[rsp] -= 0xC6` (`0x1450EB910` epilogue) and returns.
/// - No empty slot -> increments `eax`, rewrites `[rsp] -= 0x1C7` (`0x1450EB80F` loop) and returns.
pub(crate) const DRAW_SEARCH_EMPTY_STUB: [u8; 47] = [
    0x48, 0x8D, 0x1C, 0xC0, // lea rbx, [rax + 8*rax]
    0x48, 0xC1, 0xE3, 0x04, // shl rbx, 4 (group * 0x90)
    0xC5, 0xFA, 0x6F, 0x0C, 0x1A, // vmovdqu xmm1, [rdx + rbx]
    0xC4, 0xE2, 0x71, 0x08, 0xC9, // vpsignb xmm1, xmm1, xmm1
    0xC5, 0x79, 0xD7, 0xD9, // vpmovmskb r11d, xmm1
    0x45, 0x85, 0xDB, // test r11d, r11d
    0x75, 0x0B, // jnz not_found (+11 -> 0x26)
    0xFF, 0xC0, // inc eax
    0x48, 0x81, 0x2C, 0x24, 0xC7, 0x01, 0x00,
    0x00, // sub qword ptr [rsp], 0x1C7 -> 0x1450EB80F
    0xC3, // ret
    // not_found (0x26):
    0x48, 0x81, 0x2C, 0x24, 0xC6, 0x00, 0x00, 0x00, // sub qword ptr [rsp], 0xC6 -> 0x1450EB910
    0xC3, // ret
];

// === Configuration (Global + Per-Fix Diagnostic Opt-Out Toggles) ===

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HighFpsConfig {
    pub master: bool,
    pub save_wait: bool,
    pub detail_points: bool,
    pub exposure_wait: bool,
    pub draw_search: bool,
    pub script_time: bool,
}

impl HighFpsConfig {
    pub(crate) fn from_env() -> Self {
        let master =
            parse_toggle_env(pegasus_core::env::var_os("PEGASUS_HIGH_FPS_FIXES").as_deref());
        Self {
            master,
            save_wait: master
                && parse_toggle_env(pegasus_core::env::var_os("PEGASUS_FIX_SAVE_WAIT").as_deref()),
            detail_points: master
                && parse_toggle_env(
                    pegasus_core::env::var_os("PEGASUS_FIX_DETAIL_POINTS").as_deref(),
                ),
            exposure_wait: master
                && parse_toggle_env(
                    pegasus_core::env::var_os("PEGASUS_FIX_EXPOSURE_WAIT").as_deref(),
                ),
            draw_search: master
                && parse_toggle_env(
                    pegasus_core::env::var_os("PEGASUS_FIX_DRAW_SEARCH").as_deref(),
                ),
            script_time: master
                && parse_toggle_env(
                    pegasus_core::env::var_os("PEGASUS_FIX_SCRIPT_TIME").as_deref(),
                ),
        }
    }
}

pub(crate) fn parse_toggle_env(raw: Option<&OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            let t = s.trim();
            !(t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false"))
        }
    }
}

// === Strict Fail-Closed Byte Verification & Rollback Helpers ===

/// Returns `true` strictly when live image bytes at `rva` match `expected` byte-for-byte.
///
/// # Safety
/// `img.rva(rva)..img.rva(rva) + expected.len()` must lie within mapped readable memory.
#[inline]
pub(crate) unsafe fn verify_bytes(img: TitleImage, rva: usize, expected: &[u8]) -> bool {
    // SAFETY: Upheld by caller contract.
    unsafe { img.code_slice(rva, expected.len()) == expected }
}

/// Atomically restores a previously patched byte span (e.g. a detour entry or call site)
/// when a sibling patch in a multi-site fix fails.
///
/// # Safety
/// `rva` must lie within mapped title code that currently contains `patched`.
unsafe fn rollback_span(img: TitleImage, rva: usize, patched: &[u8], orig: &[u8], label: &str) {
    // SAFETY: Upheld by caller contract.
    if let Err(err) = unsafe { img.install_patch(rva, patched, orig) } {
        tracing::error!(
            rva = format_args!("{rva:#x}"),
            site = label,
            "high_fps_fixes: rollback failed ({err})"
        );
    }
}

// === (a) fix_save_wait: Monotonic 30-Hz Clamped Virtual Frame Clock ===

/// Monotonic 30-Hz-clamped virtual frame counter.
///
/// Advances by at most `1` tick every `33.333 ms` (`30 Hz`). Never returns `0`
/// (since `0` is RAGE's "no timeout" sentinel at `[ExternalAllocHandle + 0x04]`).
#[derive(Clone, Debug)]
pub(crate) struct VirtualClock30Hz {
    tick: u32,
    last_advance_ns: u64,
    initialized: bool,
}

impl VirtualClock30Hz {
    pub(crate) const fn new() -> Self {
        Self {
            tick: 1,
            last_advance_ns: 0,
            initialized: false,
        }
    }

    /// Samples the virtual 30-Hz tick at monotonic timestamp `now_ns`.
    pub(crate) fn sample_at_ns(&mut self, now_ns: u64) -> u32 {
        if !self.initialized {
            self.initialized = true;
            self.last_advance_ns = now_ns;
            return self.tick;
        }
        if now_ns <= self.last_advance_ns {
            return self.tick;
        }
        let elapsed = now_ns - self.last_advance_ns;
        if elapsed >= VIRTUAL_30HZ_TICK_NS {
            // Advance at most 1 tick per sample so loading hitches cannot burn the entire
            // 100-frame save timeout in a single stall, while preserving fractional phase
            // across 60/120/240 FPS frames when elapsed < 2 ticks.
            self.tick = Self::next_nonzero_tick(self.tick);
            if elapsed < VIRTUAL_30HZ_TICK_NS * 2 {
                self.last_advance_ns = self.last_advance_ns.saturating_add(VIRTUAL_30HZ_TICK_NS);
            } else {
                self.last_advance_ns = now_ns;
            }
        }
        self.tick
    }

    /// Computes a non-zero virtual deadline `now + timeout_frames`.
    #[inline]
    pub(crate) const fn deadline_from(now: u32, timeout_frames: u32) -> u32 {
        if timeout_frames == 0 {
            return 0;
        }
        let d = now.wrapping_add(timeout_frames);
        if d == 0 { 1 } else { d }
    }

    /// Wrap-safe comparison matching retail `now > deadline`.
    #[inline]
    pub(crate) const fn is_expired(now: u32, deadline: u32) -> bool {
        if deadline == 0 {
            return false;
        }
        (now.wrapping_sub(deadline) as i32) > 0
    }

    #[inline]
    const fn next_nonzero_tick(cur: u32) -> u32 {
        let next = cur.wrapping_add(1);
        if next == 0 { 1 } else { next }
    }
}

struct SaveWaitState {
    epoch: Instant,
    clock: Mutex<VirtualClock30Hz>,
    is_loaded_addr: usize,
    cancel_addr: usize,
}

impl SaveWaitState {
    fn sample_tick(&self) -> u32 {
        let now_ns = self.epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        unpoison_mutex(&self.clock).sample_at_ns(now_ns)
    }
}

static SAVE_WAIT_STATE: OnceLock<SaveWaitState> = OnceLock::new();
static EXT_ALLOC_REQUEST_ORIG: TrampolineSlot = TrampolineSlot::empty();
static EXT_ALLOC_HAS_TIMED_OUT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static STAT_SAVE_WAIT_EXTENDED: AtomicU64 = AtomicU64::new(0);
static STAT_SAVE_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

extern "system" fn hook_ext_alloc_request(
    this: usize,
    size: usize,
    alloc_type: u32,
    flags: u32,
    timeout_frames: u32,
) {
    // SAFETY: Matches verified 5-arg `0x141420E90(this, size, type, flags, timeout_frames)`.
    let orig: extern "system" fn(usize, usize, u32, u32, u32) =
        unsafe { EXT_ALLOC_REQUEST_ORIG.load_fn() };
    // Pass `0` so retail leaves `[this + 4] = 0`, then stamp our 30-Hz virtual deadline.
    orig(this, size, alloc_type, flags, 0);

    if this >= 0x10000
        && timeout_frames != 0
        && let Some(state) = SAVE_WAIT_STATE.get()
    {
        let now = state.sample_tick();
        let deadline = VirtualClock30Hz::deadline_from(now, timeout_frames);
        // SAFETY: `this` is a live `ExternalAllocHandle` just populated by `orig`.
        unsafe {
            TitleImage::write_volatile::<u32>(this + 4, deadline);
        }
        STAT_SAVE_WAIT_EXTENDED.fetch_add(1, Ordering::Relaxed);
    }
}

extern "system" fn hook_ext_alloc_has_timed_out(this: usize) -> u8 {
    if this < 0x10000 {
        return 0;
    }
    let Some(state) = SAVE_WAIT_STATE.get() else {
        // SAFETY: Matches verified 1-arg `0x1425967D0(this) -> bool`.
        let orig: extern "system" fn(usize) -> u8 =
            unsafe { EXT_ALLOC_HAS_TIMED_OUT_ORIG.load_fn() };
        return orig(this);
    };
    // SAFETY: `this` is a live `ExternalAllocHandle` whose `[+4]` stores the virtual deadline.
    let deadline = unsafe { TitleImage::read_volatile::<u32>(this + 4) };
    if deadline == 0 {
        return 0;
    }
    // SAFETY: Verified retail `ExternalAllocHandle::IsLoaded` (`+0x0553_47E0`).
    let is_loaded: extern "system" fn(usize) -> u8 =
        unsafe { std::mem::transmute_copy(&state.is_loaded_addr) };
    if is_loaded(this) != 0 {
        return 0;
    }
    let now = state.sample_tick();
    if VirtualClock30Hz::is_expired(now, deadline) {
        // SAFETY: Verified retail `ExternalAllocHandle::Cancel` (`+0x006B_9940`).
        let cancel: extern "system" fn(usize) =
            unsafe { std::mem::transmute_copy(&state.cancel_addr) };
        cancel(this);
        STAT_SAVE_WAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        return 1;
    }
    0
}

fn install_save_wait(img: TitleImage) -> bool {
    // Verify ALL prologues & anchors upfront before modifying a single byte.
    // SAFETY: Mapped retail `.text` prior to title thread launch.
    let verified = unsafe {
        verify_bytes(img, EXT_ALLOC_REQUEST_FN.rva, EXT_ALLOC_REQUEST_FN.entry)
            && verify_bytes(img, EXT_ALLOC_REQUEST_ANCHOR_RVA, &EXT_ALLOC_REQUEST_ANCHOR)
            && verify_bytes(
                img,
                EXT_ALLOC_HAS_TIMED_OUT_FN.rva,
                EXT_ALLOC_HAS_TIMED_OUT_FN.entry,
            )
            && verify_bytes(
                img,
                EXT_ALLOC_HAS_TIMED_OUT_FN.rva,
                &EXT_ALLOC_HAS_TIMED_OUT_HEAD_ANCHOR,
            )
            && verify_bytes(
                img,
                EXT_ALLOC_HAS_TIMED_OUT_ANCHOR_RVA,
                &EXT_ALLOC_HAS_TIMED_OUT_ANCHOR,
            )
            && verify_bytes(img, EXT_ALLOC_IS_LOADED_RVA, &EXT_ALLOC_IS_LOADED_ANCHOR)
            && verify_bytes(img, EXT_ALLOC_CANCEL_RVA, &EXT_ALLOC_CANCEL_ANCHOR)
    };
    if !verified {
        tracing::warn!("high_fps_fixes: fix_save_wait byte verification failed; skipping");
        return false;
    }

    let _ = SAVE_WAIT_STATE.set(SaveWaitState {
        epoch: Instant::now(),
        clock: Mutex::new(VirtualClock30Hz::new()),
        is_loaded_addr: img.rva(EXT_ALLOC_IS_LOADED_RVA),
        cancel_addr: img.rva(EXT_ALLOC_CANCEL_RVA),
    });

    // SAFETY: All prologues and anchors verified above.
    if let Err(err) = unsafe {
        img.install_detour(
            &EXT_ALLOC_REQUEST_FN,
            hook_ext_alloc_request as *const () as usize,
            &EXT_ALLOC_REQUEST_ORIG,
        )
    } {
        tracing::warn!("high_fps_fixes: fix_save_wait Request detour failed ({err})");
        return false;
    }

    // Capture live patched bytes of Request so we can roll back atomically if HasTimedOut fails.
    // SAFETY: Mapped retail `.text` freshly patched by `install_detour`.
    let req_patched = unsafe {
        img.code_slice(EXT_ALLOC_REQUEST_FN.rva, EXT_ALLOC_REQUEST_FN.entry.len())
            .to_vec()
    };

    // SAFETY: Prologue verified above.
    if let Err(err) = unsafe {
        img.install_detour(
            &EXT_ALLOC_HAS_TIMED_OUT_FN,
            hook_ext_alloc_has_timed_out as *const () as usize,
            &EXT_ALLOC_HAS_TIMED_OUT_ORIG,
        )
    } {
        tracing::warn!(
            "high_fps_fixes: fix_save_wait HasTimedOut detour failed ({err}); rolling back Request"
        );
        // SAFETY: Restores exact retail bytes captured before detour.
        unsafe {
            rollback_span(
                img,
                EXT_ALLOC_REQUEST_FN.rva,
                &req_patched,
                EXT_ALLOC_REQUEST_FN.entry,
                "ExternalAllocHandle::Request",
            );
        }
        EXT_ALLOC_REQUEST_ORIG.atomic().store(0, Ordering::Release);
        return false;
    }

    tracing::info!(
        request = format_args!("{:#x}", EXT_ALLOC_REQUEST_FN.rva),
        has_timed_out = format_args!("{:#x}", EXT_ALLOC_HAS_TIMED_OUT_FN.rva),
        "high_fps_fixes: armed fix_save_wait (30-Hz virtual timeout clock)"
    );
    true
}

// === (b) fix_detail_points: 256-Float Stack Buffer Clamper & Fail-Closed Verifier ===

/// Maximum number of per-object extra detail points that can safely expand across
/// `active_cameras` into RAGE's 256-float stack buffer without overflowing.
#[inline]
pub const fn max_detail_points_for_cameras(active_cameras: usize) -> usize {
    match DETAIL_POINTS_STACK_FLOATS.checked_div(active_cameras) {
        Some(limit) => limit,
        None => DETAIL_POINTS_STACK_FLOATS,
    }
}

/// Clamps `point_count` so `clamped * active_cameras <= DETAIL_POINTS_STACK_FLOATS`.
#[allow(dead_code)] // Ready for live retail site wiring once RVA is byte-verified.
#[inline]
pub const fn clamp_detail_points_len(point_count: usize, active_cameras: usize) -> usize {
    let limit = max_detail_points_for_cameras(active_cameras);
    if point_count > limit {
        limit
    } else {
        point_count
    }
}

/// Trims an in-place slice of extra detail points when `len * active_cameras > 256`,
/// dropping the oldest prefix entries and compacting the newest points to `0..new_len`.
///
/// Returns `(new_len, dropped_count)`.
#[allow(dead_code)] // Ready for live retail site wiring once RVA is byte-verified.
pub fn trim_detail_points_in_place<T: Copy>(
    points: &mut [T],
    len: usize,
    active_cameras: usize,
) -> (usize, usize) {
    let usable_len = len.min(points.len());
    let limit = max_detail_points_for_cameras(active_cameras);
    if usable_len <= limit {
        return (usable_len, 0);
    }
    let dropped = usable_len - limit;
    if limit > 0 {
        points.copy_within(dropped..usable_len, 0);
    }
    (limit, dropped)
}

/// Descriptor for a byte-verified retail detail-points drain site.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DetailPointsSite<'a> {
    pub rva: usize,
    pub expected_bytes: &'a [u8],
}

/// Retail site slot for `fix_detail_points`.
///
/// Strictly `None` until the exact retail `float[256]` stack-buffer drain site is
/// positively located and byte-verified in `game_scarlett_master.exe` (zero speculative
/// or guessed patching).
const RETAIL_DETAIL_POINTS_SITE: Option<DetailPointsSite<'static>> = None;

fn install_detail_points_with_site(img: TitleImage, site: Option<DetailPointsSite<'_>>) -> bool {
    let Some(site) = site else {
        tracing::info!(
            stack_floats = DETAIL_POINTS_STACK_FLOATS,
            max_points_4cam = max_detail_points_for_cameras(4),
            "high_fps_fixes: fix_detail_points clamper ready; parked fail-closed (0 bytes patched) pending live retail RVA verification"
        );
        return false;
    };
    // SAFETY: Caller supplies a mapped site inside `img` for verification.
    if !unsafe { verify_bytes(img, site.rva, site.expected_bytes) } {
        tracing::warn!(
            rva = format_args!("{:#x}", site.rva),
            "high_fps_fixes: fix_detail_points byte verification failed; skipping fail-closed"
        );
        return false;
    }
    true
}

// === (c) fix_exposure_wait: Missing UAV Barriers in 3-Dispatch Brightness Histogram ===

/// Exact 32-byte `D3D12_RESOURCE_BARRIER` layout (`D3D12_RESOURCE_BARRIER_TYPE_UAV = 2`,
/// `Resource = NULL` -> all pending UAV writes complete before next compute dispatch).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct D3d12UavBarrier {
    pub kind: u32,
    pub flags: u32,
    pub resource: u64,
    pub _pad: [u64; 2],
}

impl D3d12UavBarrier {
    pub const ALL_UAV: Self = Self {
        kind: 2,
        flags: 0,
        resource: 0,
        _pad: [0, 0],
    };
}

static EXPOSURE_DISPATCH_ADDR: AtomicUsize = AtomicUsize::new(0);
static STAT_EXPOSURE_UAV_BARRIERS: AtomicU64 = AtomicU64::new(0);

#[inline]
unsafe fn emit_all_uav_barrier_for_ctx(ctx: usize) -> bool {
    if ctx < 0x10000 {
        return false;
    }
    // SAFETY: Verified `grcContext::Dispatch` (`+0x0005_6A30`) loads command list at `[ctx + 0x127C8]`.
    let cmdlist = unsafe { TitleImage::read::<usize>(ctx + GRC_CTX_CMDLIST_OFFSET) };
    if cmdlist < 0x10000 {
        return false;
    }
    // SAFETY: Live `ID3D12GraphicsCommandList` COM object whose vtable slot 26 (`+0xD0`) is `ResourceBarrier`.
    let vtable = unsafe { TitleImage::read::<usize>(cmdlist) };
    if vtable < 0x10000 {
        return false;
    }
    // SAFETY: Verified COM vtable slot 26 (`+0xD0`) signature `(cmdlist, num_barriers, barriers)`.
    let fn_ptr =
        unsafe { TitleImage::read::<usize>(vtable + CMDLIST_RESOURCE_BARRIER_VTABLE_OFFSET) };
    if fn_ptr < 0x10000 {
        return false;
    }
    let resource_barrier: extern "system" fn(usize, u32, *const D3d12UavBarrier) =
        unsafe { std::mem::transmute_copy(&fn_ptr) };
    let barrier = D3d12UavBarrier::ALL_UAV;
    resource_barrier(cmdlist, 1, &barrier);
    STAT_EXPOSURE_UAV_BARRIERS.fetch_add(1, Ordering::Relaxed);
    true
}

extern "system" fn hook_histogram_dispatch_with_uav_barrier(ctx: usize, x: u32, y: u32, z: u32) {
    let dispatch_addr = EXPOSURE_DISPATCH_ADDR.load(Ordering::Acquire);
    if dispatch_addr >= 0x10000 {
        // Call `grcContext::Dispatch` at its live entry so `phoenix_rage` chains transparently.
        // SAFETY: Matches verified 4-arg `grcContext::Dispatch(ctx, x, y, z)`.
        let dispatch: extern "system" fn(usize, u32, u32, u32) =
            unsafe { std::mem::transmute_copy(&dispatch_addr) };
        dispatch(ctx, x, y, z);
    }
    // Inject the missing UAV barrier between `clear -> count` and `count -> average`.
    // SAFETY: `ctx` was just passed into `grcContext::Dispatch`.
    unsafe {
        let _ = emit_all_uav_barrier_for_ctx(ctx);
    }
}

fn install_exposure_wait(img: TitleImage) -> bool {
    // Verify ALL 4 anchors and all 3 histogram dispatch calls upfront.
    // SAFETY: Mapped retail `.text` prior to title thread launch.
    let verified = unsafe {
        verify_bytes(img, AVG_LUM_CLEAR_ANCHOR_RVA, &AVG_LUM_CLEAR_ANCHOR)
            && verify_bytes(img, AVG_LUM_CLEAR_CALL.rva, &AVG_LUM_CLEAR_CALL.bytes)
            && verify_bytes(img, AVG_LUM_COUNT_ANCHOR_RVA, &AVG_LUM_COUNT_ANCHOR)
            && verify_bytes(img, AVG_LUM_COUNT_CALL.rva, &AVG_LUM_COUNT_CALL.bytes)
            && verify_bytes(img, AVG_LUM_AVG_CALL_RVA, &AVG_LUM_AVG_CALL_BYTES)
            && verify_bytes(
                img,
                GRC_CONTEXT_DISPATCH_ANCHOR_RVA,
                &GRC_CONTEXT_DISPATCH_ANCHOR,
            )
    };
    if !verified {
        tracing::warn!("high_fps_fixes: fix_exposure_wait byte verification failed; skipping");
        return false;
    }

    EXPOSURE_DISPATCH_ADDR.store(img.rva(GRC_CONTEXT_DISPATCH_RVA), Ordering::Release);
    let hook_addr = hook_histogram_dispatch_with_uav_barrier as *const () as usize;

    // SAFETY: Exact 5-byte call site verified above.
    if let Err(err) = unsafe { img.install_call_site(&AVG_LUM_CLEAR_CALL, hook_addr) } {
        EXPOSURE_DISPATCH_ADDR.store(0, Ordering::Release);
        tracing::warn!("high_fps_fixes: fix_exposure_wait clear call-site patch failed ({err})");
        return false;
    }

    // Capture live 5 patched bytes immediately for atomic rollback if the 2nd call site fails.
    // SAFETY: Mapped `.text` freshly rewritten by `install_call_site`.
    let mut clear_patched = [0u8; 5];
    unsafe {
        clear_patched.copy_from_slice(img.code_slice(AVG_LUM_CLEAR_CALL.rva, 5));
    }

    // SAFETY: Exact 5-byte call site verified above.
    if let Err(err) = unsafe { img.install_call_site(&AVG_LUM_COUNT_CALL, hook_addr) } {
        tracing::warn!(
            "high_fps_fixes: fix_exposure_wait count call-site patch failed ({err}); rolling back clear"
        );
        // SAFETY: Restores original 5 bytes at `AVG_LUM_CLEAR_CALL`.
        unsafe {
            rollback_span(
                img,
                AVG_LUM_CLEAR_CALL.rva,
                &clear_patched,
                &AVG_LUM_CLEAR_CALL.bytes,
                "avgLum_clear_call",
            );
        }
        EXPOSURE_DISPATCH_ADDR.store(0, Ordering::Release);
        return false;
    }

    tracing::info!(
        clear_call = format_args!("{:#x}", AVG_LUM_CLEAR_CALL.rva),
        count_call = format_args!("{:#x}", AVG_LUM_COUNT_CALL.rva),
        avg_call = format_args!("{:#x}", AVG_LUM_AVG_CALL_RVA),
        "high_fps_fixes: armed fix_exposure_wait (2 UAV barriers across brightness histogram)"
    );
    true
}

// === (d) fix_draw_search: Swiss-Table `0x80` Empty-Slot Termination Fix ===

/// Pure Rust model of RAGE's Abseil-style `vpsignb` (`0x80`) empty-slot test.
///
/// Returns a 16-bit mask with bit `i` set strictly when `ctrl[i] == 0x80` (`SWISS_CTRL_EMPTY`),
/// ignoring occupied slots (`0x00..=0x7F`) and tombstones (`0xFE` / `0xFF`).
#[cfg(test)]
#[inline]
pub(crate) fn swiss_match_empty_mask(ctrl: &[u8; 16]) -> u16 {
    let mut mask = 0u16;
    for (i, &b) in ctrl.iter().enumerate() {
        // Exact signed-byte equivalent of `vpsignb xmm, xmm, xmm`:
        // for i8 `x`: if x < 0 => -x (wrapping); ONLY -128 (0x80) stays negative (bit 7 = 1)!
        let signed = b as i8;
        let out = if signed < 0 {
            signed.wrapping_neg()
        } else {
            signed
        };
        if (out as u8) & 0x80 != 0 {
            mask |= 1u16 << i;
        }
    }
    mask
}

/// Synthetic Swiss-table group layout matching retail `+0x050E_B750` (16 ctrl bytes + 16 slots).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SwissGroup {
    pub ctrl: [u8; 16],
    pub keys: [u32; 16],
    pub values: [u16; 16],
}

#[cfg(test)]
impl SwissGroup {
    pub(crate) const fn empty() -> Self {
        Self {
            ctrl: [SWISS_CTRL_EMPTY; 16],
            keys: [0; 16],
            values: [0; 16],
        }
    }
}

/// Reference Swiss-table search with `0x80` empty-slot termination AND bounded probe cap.
///
/// Returns `(Option<value>, groups_probed)`.
#[cfg(test)]
pub(crate) fn swiss_search_bounded(
    groups: &[SwissGroup],
    hash: u32,
    key: u32,
) -> (Option<u16>, usize) {
    let group_count = groups.len();
    if group_count == 0 || !group_count.is_power_of_two() {
        return (None, 0);
    }
    let mask = group_count - 1;
    let h2 = (hash & 0x7F) as u8;
    let mut g = ((hash >> 7) as usize) & mask;

    for probed in 1..=group_count {
        let group = &groups[g];
        for i in 0..16 {
            if group.ctrl[i] == h2 && group.keys[i] == key {
                return (Some(group.values[i]), probed);
            }
        }
        // Missing in retail `+0x050E_B9D1`: stop immediately if ANY slot is `0x80` (empty),
        // while continuing past `0xFE` tombstones!
        if swiss_match_empty_mask(&group.ctrl) != 0 {
            return (None, probed);
        }
        g = (g + 1) & mask;
    }
    (None, group_count)
}

struct DrawSearchGlobals {
    group_count_addr: usize,
    table_ptr_addr: usize,
}

static DRAW_SEARCH_GLOBALS: OnceLock<DrawSearchGlobals> = OnceLock::new();
static DRAW_SEARCH_ORIG: TrampolineSlot = TrampolineSlot::empty();
static STAT_DRAW_SEARCH_EMPTY_GUARD: AtomicU64 = AtomicU64::new(0);

extern "system" fn hook_draw_search_entry(
    a1: u32,
    a2: usize,
    a3: usize,
    a4: u16,
    a5: u16,
    a6: u8,
    a7: u8,
) {
    if let Some(g) = DRAW_SEARCH_GLOBALS.get() {
        // SAFETY: Verified retail globals (`+0x0876_FC48` group count, `+0x0876_FC50` table ptr).
        let (group_count, table_ptr) = unsafe {
            (
                TitleImage::read_volatile::<u32>(g.group_count_addr),
                TitleImage::read_volatile::<usize>(g.table_ptr_addr),
            )
        };
        if group_count == 0 || !group_count.is_power_of_two() || table_ptr < 0x10000 {
            let n = STAT_DRAW_SEARCH_EMPTY_GUARD.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    guarded = n,
                    group_count,
                    table_ptr = format_args!("{table_ptr:#x}"),
                    "high_fps_fixes: guarded uninitialized/invalid draw-search Swiss table"
                );
            }
            return;
        }
    }
    // SAFETY: Matches verified 7-arg `0x1450EB750` Win64 void ABI.
    let orig: extern "system" fn(u32, usize, usize, u16, u16, u8, u8) =
        unsafe { DRAW_SEARCH_ORIG.load_fn() };
    orig(a1, a2, a3, a4, a5, a6, a7);
}

fn install_draw_search(img: TitleImage) -> bool {
    // Verify prologue, loop header, epilogue, and the 7-byte missing-0x80 patch site upfront.
    // SAFETY: Mapped retail `.text` prior to title thread launch.
    let verified = unsafe {
        verify_bytes(img, DRAW_SEARCH_FN.rva, DRAW_SEARCH_FN.entry)
            && verify_bytes(img, DRAW_SEARCH_LOOP_ANCHOR_RVA, &DRAW_SEARCH_LOOP_ANCHOR)
            && verify_bytes(img, DRAW_SEARCH_EPILOGUE_RVA, &DRAW_SEARCH_EPILOGUE_ANCHOR)
            && verify_bytes(img, DRAW_SEARCH_INC_JMP_RVA, &DRAW_SEARCH_INC_JMP_BYTES)
    };
    if !verified {
        tracing::warn!("high_fps_fixes: fix_draw_search byte verification failed; skipping");
        return false;
    }

    let _ = DRAW_SEARCH_GLOBALS.set(DrawSearchGlobals {
        group_count_addr: img.rva(DRAW_SEARCH_GROUP_COUNT_RVA),
        table_ptr_addr: img.rva(DRAW_SEARCH_TABLE_PTR_RVA),
    });

    // 1. Install the 47-byte `0x80` empty-slot termination PIC stub at `+0x050E_B9D1`.
    // SAFETY: Exact 7-byte site + loop/epilogue targets verified above.
    if let Err(err) = unsafe {
        pegasus_loader::call_stub(
            img.rva(DRAW_SEARCH_INC_JMP_RVA),
            &DRAW_SEARCH_INC_JMP_BYTES,
            &DRAW_SEARCH_EMPTY_STUB,
        )
    } {
        tracing::warn!("high_fps_fixes: fix_draw_search call_stub failed ({err})");
        return false;
    }

    // Capture live 7 patched bytes so we can roll back cleanly if entry detour fails.
    // SAFETY: Mapped `.text` freshly rewritten by `call_stub`.
    let mut stub_patched = [0u8; 7];
    unsafe {
        stub_patched.copy_from_slice(img.code_slice(DRAW_SEARCH_INC_JMP_RVA, 7));
    }

    // 2. Install entry guard detour preventing `group_count == 0` underflow (`dec r10d -> 0xFFFFFFFF`).
    // SAFETY: Prologue verified above.
    if let Err(err) = unsafe {
        img.install_detour(
            &DRAW_SEARCH_FN,
            hook_draw_search_entry as *const () as usize,
            &DRAW_SEARCH_ORIG,
        )
    } {
        tracing::warn!(
            "high_fps_fixes: fix_draw_search entry detour failed ({err}); rolling back 0x80 stub"
        );
        // SAFETY: Restores original 7 bytes at `+0x050E_B9D1`.
        unsafe {
            rollback_span(
                img,
                DRAW_SEARCH_INC_JMP_RVA,
                &stub_patched,
                &DRAW_SEARCH_INC_JMP_BYTES,
                "draw_search_inc_jmp",
            );
        }
        return false;
    }

    tracing::info!(
        entry = format_args!("{:#x}", DRAW_SEARCH_FN.rva),
        empty_stub = format_args!("{:#x}", DRAW_SEARCH_INC_JMP_RVA),
        epilogue = format_args!("{:#x}", DRAW_SEARCH_EPILOGUE_RVA),
        "high_fps_fixes: armed fix_draw_search (Swiss-table 0x80 termination + empty-table guard)"
    );
    true
}

// === (e) fix_script_time: Dynamic 30-FPS -> Live-FPS `.ysc` Frame-Count Scaling ===

/// Scales a 30-FPS-authored script frame count (`base_frames_30hz`) to live frame time `dt_sec`.
///
/// - At 30 FPS (`dt = 1/30`): returns `base_frames_30hz`.
/// - At 60 FPS (`dt = 1/60`): returns `2 * base_frames_30hz`.
/// - At 120 FPS (`dt = 1/120`): returns `4 * base_frames_30hz`.
/// - At 240 FPS (`dt = 1/240`): returns `8 * base_frames_30hz`.
/// - Non-finite / zero / negative `dt_sec`: falls back safely to `base_frames_30hz`.
#[inline]
pub fn scale_frames_30hz_to_dt(base_frames_30hz: u32, dt_sec: f32) -> u32 {
    if base_frames_30hz == 0 {
        return 0;
    }
    if !dt_sec.is_finite() || dt_sec <= 1.0e-5 {
        return base_frames_30hz;
    }
    // Clamp live timestep to [2 ms (500 FPS), 66.67 ms (15 FPS)] to prevent spikes or stalls
    // from blowing up or zeroing out mission/minigame counters.
    let dt_clamped = (dt_sec as f64).clamp(1.0 / 500.0, 1.0 / 15.0);
    let scaled = ((base_frames_30hz as f64) * (1.0 / 30.0) / dt_clamped).round();
    if !scaled.is_finite() || scaled < 1.0 {
        1
    } else if scaled >= u32::MAX as f64 {
        u32::MAX
    } else {
        scaled as u32
    }
}

/// Encodes a plaintext RAGE VM 16-bit opcode using the verified retail multiplier (`0x843D`).
#[inline]
pub(crate) const fn encode_scr_opcode(plain_op: u16) -> u16 {
    plain_op.wrapping_mul(SCR_OP_ENCODE_MUL)
}

/// Decodes an obfuscated RAGE VM 16-bit opcode using the verified retail inverse (`0x3315`).
#[cfg(test)]
#[inline]
pub(crate) const fn decode_scr_opcode(enc_op: u16) -> u16 {
    enc_op.wrapping_mul(SCR_OP_DECODE_MUL)
}

/// Encodes operand byte `idx` (`0..12`) after a 2-byte opcode using RAGE's retail byte cipher.
#[inline]
pub(crate) const fn encode_scr_operand_byte(plain: u8, idx: usize) -> u8 {
    plain.wrapping_mul(SCR_ARG_ENCODE_MUL) ^ SCR_ARG_XOR_KEY[idx]
}

/// Decodes operand byte `idx` (`0..12`) after a 2-byte opcode using RAGE's retail byte inverse.
#[cfg(test)]
#[inline]
pub(crate) const fn decode_scr_operand_byte(enc: u8, idx: usize) -> u8 {
    (enc ^ SCR_ARG_XOR_KEY[idx]).wrapping_mul(SCR_ARG_DECODE_MUL)
}

/// Builds a 7-byte `OP 0x1C7` (`LOAD_STATIC_U32(mod_idx, byte_offset)`) instruction,
/// optionally encoded with RAGE's retail `.ysc` obfuscation cipher.
pub(crate) fn encode_load_static_u32(mod_idx: u8, byte_offset: u32, obfuscated: bool) -> [u8; 7] {
    let op = if obfuscated {
        encode_scr_opcode(SCR_OP_LOAD_STATIC_U32)
    } else {
        SCR_OP_LOAD_STATIC_U32
    };
    let op_le = op.to_le_bytes();
    let off_le = byte_offset.to_le_bytes();
    let plain_args = [mod_idx, off_le[0], off_le[1], off_le[2], off_le[3]];
    let mut out = [0u8; 7];
    out[0] = op_le[0];
    out[1] = op_le[1];
    for i in 0..5 {
        out[2 + i] = if obfuscated {
            encode_scr_operand_byte(plain_args[i], i)
        } else {
            plain_args[i]
        };
    }
    out
}

/// Builds a 2-byte `OP 0x203` (`NOP`) instruction, optionally encoded.
#[inline]
pub(crate) const fn encode_scr_nop(obfuscated: bool) -> [u8; 2] {
    let op = if obfuscated {
        encode_scr_opcode(SCR_OP_NOP)
    } else {
        SCR_OP_NOP
    };
    op.to_le_bytes()
}

/// Synthesizes a complete bytecode replacement (`orig_len >= 7`, odd remainder forbidden
/// unless `orig_len == 7` or `(orig_len - 7) % 2 == 0`) redirecting a frame-count push to
/// `LOAD_STATIC_U32(0, static_offset)` padded with 2-byte `NOP`s.
pub(crate) fn build_script_time_patch(
    orig_len: usize,
    static_offset: u32,
    obfuscated: bool,
) -> Option<Vec<u8>> {
    if orig_len < 7 || !(orig_len - 7).is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(orig_len);
    out.extend_from_slice(&encode_load_static_u32(0, static_offset, obfuscated));
    let nop = encode_scr_nop(obfuscated);
    for _ in 0..((orig_len - 7) / 2) {
        out.extend_from_slice(&nop);
    }
    Some(out)
}

/// One byte-verified `.ysc` script-time scaling rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScriptTimeRule {
    pub program_hash: u32,
    pub code_offset: usize,
    pub base_frames_30hz: u32,
    pub expected_bytes: Vec<u8>,
}

/// Parses semicolon-delimited script-time rules from `PEGASUS_SCRIPT_TIME_RULES`:
/// `<hex_hash>:<hex_offset>:<base_frames_dec>:<expected_hex_bytes>;...`
pub(crate) fn parse_script_time_rules(raw: &str) -> Vec<ScriptTimeRule> {
    let mut rules = Vec::new();
    for entry in raw.split(';') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() != 4 {
            continue;
        }
        let Ok(program_hash) = u32::from_str_radix(parts[0].trim().trim_start_matches("0x"), 16)
        else {
            continue;
        };
        let Ok(code_offset) = usize::from_str_radix(parts[1].trim().trim_start_matches("0x"), 16)
        else {
            continue;
        };
        let Ok(base_frames_30hz) = parts[2].trim().parse::<u32>() else {
            continue;
        };
        let hex_str = parts[3].trim();
        if hex_str.len() < 14 || !hex_str.len().is_multiple_of(2) {
            continue;
        }
        let mut expected_bytes = Vec::with_capacity(hex_str.len() / 2);
        let mut ok = true;
        for chunk in hex_str.as_bytes().chunks_exact(2) {
            let Ok(s) = std::str::from_utf8(chunk) else {
                ok = false;
                break;
            };
            match u8::from_str_radix(s, 16) {
                Ok(b) => expected_bytes.push(b),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok
            && base_frames_30hz > 0
            && expected_bytes.len() >= 7
            && (expected_bytes.len() - 7).is_multiple_of(2)
        {
            rules.push(ScriptTimeRule {
                program_hash,
                code_offset,
                base_frames_30hz,
                expected_bytes,
            });
        }
    }
    rules
}

#[derive(Clone, Debug)]
struct ActiveScriptSlot {
    static_offset: u32,
    base_frames_30hz: u32,
}

#[derive(Clone, Debug)]
struct ActiveScriptProgram {
    prog_addr: usize,
    static_ptr: usize,
    slots: Vec<ActiveScriptSlot>,
}

struct ScriptTimeRegistry {
    rules: Vec<ScriptTimeRule>,
    active: Vec<ActiveScriptProgram>,
}

impl ScriptTimeRegistry {
    fn new(rules: Vec<ScriptTimeRule>) -> Self {
        Self {
            rules,
            active: Vec::new(),
        }
    }

    fn rules_for_program(&self, program_hash: u32) -> Vec<ScriptTimeRule> {
        self.rules
            .iter()
            .filter(|r| r.program_hash == program_hash)
            .cloned()
            .collect()
    }

    fn register(&mut self, prog_addr: usize, static_ptr: usize, slots: Vec<ActiveScriptSlot>) {
        self.active.retain(|p| p.prog_addr != prog_addr);
        self.active.push(ActiveScriptProgram {
            prog_addr,
            static_ptr,
            slots,
        });
    }

    fn unregister(&mut self, prog_addr: usize) {
        self.active.retain(|p| p.prog_addr != prog_addr);
    }

    fn refresh_all(&self, dt_sec: f32) -> usize {
        let mut updated = 0usize;
        for prog in &self.active {
            if prog.static_ptr < 0x10000 {
                continue;
            }
            for slot in &prog.slots {
                let scaled = scale_frames_30hz_to_dt(slot.base_frames_30hz, dt_sec);
                // SAFETY: `prog.static_ptr` is owned by a live linked `scrProgram` unregistered
                // before `scrProgram::~scrProgram` frees `[prog + 0x158]`, and `static_offset`
                // is 4-byte aligned inside the grown static allocation.
                unsafe {
                    TitleImage::write_volatile::<u32>(
                        prog.static_ptr + slot.static_offset as usize,
                        scaled,
                    );
                }
                updated += 1;
            }
        }
        updated
    }
}

struct ScriptTimeState {
    timestep_addr: usize,
    registry: Mutex<ScriptTimeRegistry>,
}

static SCRIPT_TIME_STATE: OnceLock<ScriptTimeState> = OnceLock::new();
static SCR_PROGRAM_LINK_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SCR_PROGRAM_DTOR_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FW_TIMER_UPDATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static STAT_SCRIPT_PATCHED_SITES: AtomicU64 = AtomicU64::new(0);
static SCRIPT_TIME_ARMED: AtomicBool = AtomicBool::new(false);

/// Verifies via read-only `VirtualQuery` that `[addr .. addr + len)` is committed
/// readable & writable memory before verifying or patching script bytecode.
#[cfg(windows)]
fn is_committed_rw_span(addr: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_READWRITE, VirtualQuery,
    };
    if addr < 0x10000 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut cur = addr;
    while cur < end {
        let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::zeroed();
        // SAFETY: Read-only OS query on a candidate virtual address.
        let queried = unsafe {
            VirtualQuery(
                cur as *const _,
                mbi.as_mut_ptr(),
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 {
            return false;
        }
        // SAFETY: `VirtualQuery` succeeded and populated `mbi`.
        let mbi = unsafe { mbi.assume_init() };
        let prot = mbi.Protect;
        let writable = (prot & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)) != 0
            && (prot & (PAGE_GUARD | PAGE_NOACCESS)) == 0;
        if mbi.State != MEM_COMMIT || !writable || mbi.RegionSize == 0 {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

#[cfg(not(windows))]
fn is_committed_rw_span(addr: usize, len: usize) -> bool {
    addr >= 0x10000 && len > 0
}

/// Computes 4-byte-aligned `(base_slot_offset, new_static_size)` when appending
/// `rule_count` 4-byte dynamic script-time slots, failing closed (`None`) on any
/// arithmetic overflow rather than wrapping downward.
#[inline]
pub(crate) fn compute_grown_static_layout(
    orig_static_size: u32,
    rule_count: usize,
) -> Option<(u32, u32)> {
    let base_slot_off = orig_static_size.checked_add(3)? & !3;
    let extra_bytes = u32::try_from(rule_count).ok()?.checked_mul(4)?;
    let new_static_size = base_slot_off.checked_add(extra_bytes)?;
    Some((base_slot_off, new_static_size))
}

extern "system" fn hook_scr_program_link(prog: usize) -> usize {
    // SAFETY: Matches verified 1-arg `scrProgram::Link(this)` (`+0x03E0_9470`).
    let orig: extern "system" fn(usize) -> usize = unsafe { SCR_PROGRAM_LINK_ORIG.load_fn() };
    if prog < 0x10000 {
        return orig(prog);
    }
    let Some(state) = SCRIPT_TIME_STATE.get() else {
        return orig(prog);
    };

    // SAFETY: `prog` is a live `scrProgram` entering `Link` before static allocation.
    let (version, name_hash, code_ptr, obfuscated) = unsafe {
        (
            TitleImage::read::<u16>(prog + SCR_PROG_VERSION_OFF),
            TitleImage::read::<u32>(prog + SCR_PROG_NAME_HASH_OFF),
            TitleImage::read::<usize>(prog + SCR_PROG_CODE_PTR_OFF),
            (TitleImage::read::<u8>(prog + SCR_PROG_FLAGS_OFF) & 1) != 0,
        )
    };
    if version != SCR_PROG_VERSION_RETAIL || code_ptr < 0x10000 {
        return orig(prog);
    }

    let candidate_rules = unpoison_mutex(&state.registry).rules_for_program(name_hash);
    if candidate_rules.is_empty() {
        return orig(prog);
    }

    // Verify every candidate rule fail-closed against live committed bytecode before growing statics.
    let mut verified_rules = Vec::new();
    for rule in candidate_rules {
        let Some(end_off) = rule.code_offset.checked_add(rule.expected_bytes.len()) else {
            continue;
        };
        if end_off > SCR_PROG_MAX_CODE_OFFSET {
            continue;
        }
        let Some(site_addr) = code_ptr.checked_add(rule.code_offset) else {
            continue;
        };
        if !is_committed_rw_span(site_addr, rule.expected_bytes.len()) {
            continue;
        }
        // SAFETY: `site_addr..site_addr + expected_bytes.len()` verified committed RW above.
        let actual = unsafe {
            std::slice::from_raw_parts(site_addr as *const u8, rule.expected_bytes.len())
        };
        if actual == rule.expected_bytes.as_slice() {
            verified_rules.push(rule);
        } else {
            tracing::warn!(
                program = format_args!("{name_hash:#010x}"),
                offset = format_args!("{:#x}", rule.code_offset),
                "high_fps_fixes: fix_script_time bytecode mismatch; skipping rule fail-closed"
            );
        }
    }
    if verified_rules.is_empty() {
        return orig(prog);
    }

    // Grow `[prog + 0x128]` (static_data_size) and ensure 4-byte alignment `[prog + 0x12C] >= 4`
    // BEFORE `orig(prog)` allocates `[prog + 0x158]`.
    // SAFETY: Verified `scrProgram::Link` static allocation offsets (`+0x128`, `+0x12C`).
    let (orig_static_size, orig_static_align) = unsafe {
        (
            TitleImage::read::<u32>(prog + SCR_PROG_STATIC_SIZE_OFF),
            TitleImage::read::<u32>(prog + SCR_PROG_STATIC_ALIGN_OFF),
        )
    };
    let Some((base_slot_off, new_static_size)) =
        compute_grown_static_layout(orig_static_size, verified_rules.len())
    else {
        tracing::warn!(
            program = format_args!("{name_hash:#010x}"),
            orig_static_size,
            rules = verified_rules.len(),
            "high_fps_fixes: fix_script_time static-size overflow; skipping program fail-closed"
        );
        return orig(prog);
    };
    // SAFETY: `prog` is owned exclusively by the linking thread before `orig(prog)`.
    unsafe {
        TitleImage::write::<u32>(prog + SCR_PROG_STATIC_SIZE_OFF, new_static_size);
        if orig_static_align < 4 {
            TitleImage::write::<u32>(prog + SCR_PROG_STATIC_ALIGN_OFF, 4);
        }
    }

    let ret = orig(prog);

    // SAFETY: `orig(prog)` populated `[prog + 0x158]` with the newly allocated static data block.
    let static_ptr = unsafe { TitleImage::read::<usize>(prog + SCR_PROG_STATIC_PTR_OFF) };
    if static_ptr < 0x10000 {
        return ret;
    }

    // SAFETY: Verified `fwTimer::sm_GameTime.timestep_sec` global (`+0x0ABB_EF4C`).
    let dt = unsafe { TitleImage::read_volatile::<f32>(state.timestep_addr) };
    let mut active_slots = Vec::with_capacity(verified_rules.len());
    for (idx, rule) in verified_rules.into_iter().enumerate() {
        let slot_offset = base_slot_off + (idx as u32) * 4;
        let Some(patch_bytes) =
            build_script_time_patch(rule.expected_bytes.len(), slot_offset, obfuscated)
        else {
            continue;
        };
        let initial = scale_frames_30hz_to_dt(rule.base_frames_30hz, dt);
        // SAFETY: `static_ptr + slot_offset` lies inside the grown 4-byte-aligned static block,
        // and `code_ptr + rule.code_offset` was bounds- and byte-verified above.
        unsafe {
            TitleImage::write_volatile::<u32>(static_ptr + slot_offset as usize, initial);
            std::ptr::copy_nonoverlapping(
                patch_bytes.as_ptr(),
                (code_ptr + rule.code_offset) as *mut u8,
                patch_bytes.len(),
            );
        }
        active_slots.push(ActiveScriptSlot {
            static_offset: slot_offset,
            base_frames_30hz: rule.base_frames_30hz,
        });
        STAT_SCRIPT_PATCHED_SITES.fetch_add(1, Ordering::Relaxed);
    }

    if !active_slots.is_empty() {
        std::sync::atomic::fence(Ordering::Release);
        unpoison_mutex(&state.registry).register(prog, static_ptr, active_slots);
    }
    ret
}

extern "system" fn hook_scr_program_dtor(prog: usize) {
    if prog >= 0x10000
        && let Some(state) = SCRIPT_TIME_STATE.get()
    {
        // Unregister BEFORE `orig` frees `[prog + 0x158]` so `fwTimer::Update` never sees a UAF.
        unpoison_mutex(&state.registry).unregister(prog);
    }
    // SAFETY: Matches verified 1-arg `scrProgram::~scrProgram(this)` (`+0x0197_CB90`).
    let orig: extern "system" fn(usize) = unsafe { SCR_PROGRAM_DTOR_ORIG.load_fn() };
    orig(prog);
}

extern "system" fn hook_fw_timer_update() {
    // SAFETY: Matches verified 0-arg `fwTimer::Update()` (`+0x0222_64D0`).
    let orig: extern "system" fn() = unsafe { FW_TIMER_UPDATE_ORIG.load_fn() };
    orig();

    if let Some(state) = SCRIPT_TIME_STATE.get() {
        // SAFETY: Verified `fwTimer::sm_GameTime.timestep_sec` global (`+0x0ABB_EF4C`).
        let dt = unsafe { TitleImage::read_volatile::<f32>(state.timestep_addr) };
        let reg = unpoison_mutex(&state.registry);
        if !reg.active.is_empty() {
            let _ = reg.refresh_all(dt);
        }
    }
}

fn install_script_time(img: TitleImage) -> bool {
    // Verify ALL 3 prologues + ALL 3 internal anchors upfront before patching a single byte.
    // SAFETY: Mapped retail `.text` prior to title thread launch.
    let verified = unsafe {
        verify_bytes(img, SCR_PROGRAM_LINK_FN.rva, SCR_PROGRAM_LINK_FN.entry)
            && verify_bytes(
                img,
                SCR_PROGRAM_LINK_STAT_ANCHOR_RVA,
                &SCR_PROGRAM_LINK_STAT_ANCHOR,
            )
            && verify_bytes(img, SCR_PROGRAM_DTOR_FN.rva, SCR_PROGRAM_DTOR_FN.entry)
            && verify_bytes(img, SCR_PROGRAM_DTOR_ANCHOR_RVA, &SCR_PROGRAM_DTOR_ANCHOR)
            && verify_bytes(img, FW_TIMER_UPDATE_FN.rva, FW_TIMER_UPDATE_FN.entry)
            && verify_bytes(img, FW_TIMER_TICK_TS_ANCHOR_RVA, &FW_TIMER_TICK_TS_ANCHOR)
    };
    if !verified {
        tracing::warn!("high_fps_fixes: fix_script_time byte verification failed; skipping");
        return false;
    }

    let env_rules = pegasus_core::env::var_os("PEGASUS_SCRIPT_TIME_RULES")
        .map(|s| parse_script_time_rules(&s.to_string_lossy()))
        .unwrap_or_default();
    let rule_count = env_rules.len();

    let _ = SCRIPT_TIME_STATE.set(ScriptTimeState {
        timestep_addr: img.rva(FW_TIMER_TIMESTEP_SEC_RVA),
        registry: Mutex::new(ScriptTimeRegistry::new(env_rules)),
    });

    // 1. Detour `scrProgram::Link`.
    // SAFETY: Prologue + anchors verified above.
    if let Err(err) = unsafe {
        img.install_detour(
            &SCR_PROGRAM_LINK_FN,
            hook_scr_program_link as *const () as usize,
            &SCR_PROGRAM_LINK_ORIG,
        )
    } {
        tracing::warn!("high_fps_fixes: fix_script_time scrProgram::Link detour failed ({err})");
        return false;
    }
    let link_patched = unsafe {
        img.code_slice(SCR_PROGRAM_LINK_FN.rva, SCR_PROGRAM_LINK_FN.entry.len())
            .to_vec()
    };

    // 2. Detour `scrProgram::~scrProgram`.
    // SAFETY: Prologue + anchors verified above.
    if let Err(err) = unsafe {
        img.install_detour(
            &SCR_PROGRAM_DTOR_FN,
            hook_scr_program_dtor as *const () as usize,
            &SCR_PROGRAM_DTOR_ORIG,
        )
    } {
        tracing::warn!(
            "high_fps_fixes: fix_script_time scrProgram::~scrProgram detour failed ({err}); rolling back Link"
        );
        unsafe {
            rollback_span(
                img,
                SCR_PROGRAM_LINK_FN.rva,
                &link_patched,
                SCR_PROGRAM_LINK_FN.entry,
                "scrProgram::Link",
            );
        }
        SCR_PROGRAM_LINK_ORIG.atomic().store(0, Ordering::Release);
        return false;
    }
    let dtor_patched = unsafe {
        img.code_slice(SCR_PROGRAM_DTOR_FN.rva, SCR_PROGRAM_DTOR_FN.entry.len())
            .to_vec()
    };

    // 3. Detour `fwTimer::Update`.
    // SAFETY: Prologue + anchors verified above.
    if let Err(err) = unsafe {
        img.install_detour(
            &FW_TIMER_UPDATE_FN,
            hook_fw_timer_update as *const () as usize,
            &FW_TIMER_UPDATE_ORIG,
        )
    } {
        tracing::warn!(
            "high_fps_fixes: fix_script_time fwTimer::Update detour failed ({err}); rolling back Link & dtor"
        );
        unsafe {
            rollback_span(
                img,
                SCR_PROGRAM_DTOR_FN.rva,
                &dtor_patched,
                SCR_PROGRAM_DTOR_FN.entry,
                "scrProgram::~scrProgram",
            );
            rollback_span(
                img,
                SCR_PROGRAM_LINK_FN.rva,
                &link_patched,
                SCR_PROGRAM_LINK_FN.entry,
                "scrProgram::Link",
            );
        }
        SCR_PROGRAM_DTOR_ORIG.atomic().store(0, Ordering::Release);
        SCR_PROGRAM_LINK_ORIG.atomic().store(0, Ordering::Release);
        return false;
    }

    SCRIPT_TIME_ARMED.store(true, Ordering::Release);
    tracing::info!(
        link = format_args!("{:#x}", SCR_PROGRAM_LINK_FN.rva),
        dtor = format_args!("{:#x}", SCR_PROGRAM_DTOR_FN.rva),
        timer_update = format_args!("{:#x}", FW_TIMER_UPDATE_FN.rva),
        timestep = format_args!("{:#x}", FW_TIMER_TIMESTEP_SEC_RVA),
        rules = rule_count,
        "high_fps_fixes: armed fix_script_time (dynamic 30-FPS -> live-FPS script frame scaling)"
    );
    true
}

/// Installs all enabled, byte-verified Phase 5A High-FPS survival fixes.
pub fn install(build_hash: &str, img: TitleImage) {
    let cfg = HighFpsConfig::from_env();
    if !cfg.master {
        tracing::info!("high_fps_fixes: disabled via PEGASUS_HIGH_FPS_FIXES=0");
        return;
    }
    if pegasus_game::hooks::hooks(build_hash).is_none() {
        tracing::warn!("high_fps_fixes: unknown build hash; skipping fail-closed");
        return;
    }

    let mut armed = 0u32;
    if cfg.save_wait {
        armed += u32::from(install_save_wait(img));
    } else {
        tracing::info!("high_fps_fixes: fix_save_wait disabled via PEGASUS_FIX_SAVE_WAIT=0");
    }

    if cfg.detail_points {
        armed += u32::from(install_detail_points_with_site(
            img,
            RETAIL_DETAIL_POINTS_SITE,
        ));
    } else {
        tracing::info!(
            "high_fps_fixes: fix_detail_points disabled via PEGASUS_FIX_DETAIL_POINTS=0"
        );
    }

    if cfg.exposure_wait {
        armed += u32::from(install_exposure_wait(img));
    } else {
        tracing::info!(
            "high_fps_fixes: fix_exposure_wait disabled via PEGASUS_FIX_EXPOSURE_WAIT=0"
        );
    }

    if cfg.draw_search {
        armed += u32::from(install_draw_search(img));
    } else {
        tracing::info!("high_fps_fixes: fix_draw_search disabled via PEGASUS_FIX_DRAW_SEARCH=0");
    }

    if cfg.script_time {
        armed += u32::from(install_script_time(img));
    } else {
        tracing::info!("high_fps_fixes: fix_script_time disabled via PEGASUS_FIX_SCRIPT_TIME=0");
    }

    tracing::info!(
        armed_fixes = armed,
        "high_fps_fixes: Phase 5A high-FPS title survival fixes initialized"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_clock_30hz_preserves_100_frame_timeout_across_30_60_120_240_fps() {
        for fps in [30u64, 60, 120, 240] {
            let mut clk = VirtualClock30Hz::new();
            let frame_ns = 1_000_000_000u64 / fps;
            let start = clk.sample_at_ns(0);
            let deadline = VirtualClock30Hz::deadline_from(start, 100);
            assert_ne!(deadline, 0);

            let mut expired_at_ms = None;
            for frame in 1..=(fps * 5) {
                let t_ns = frame * frame_ns;
                let now = clk.sample_at_ns(t_ns);
                if VirtualClock30Hz::is_expired(now, deadline) {
                    expired_at_ms = Some(t_ns / 1_000_000);
                    break;
                }
            }
            let ms = expired_at_ms.expect("100-frame timeout must expire within 5 seconds");
            // 100 frames at 30 Hz = 3,333 ms (+1 tick because retail checks `now > deadline`).
            assert!(
                (3_300..=3_450).contains(&ms),
                "at {fps} FPS, 100-frame timeout expired at {ms} ms (expected ~3366 ms)"
            );
        }
    }

    #[test]
    fn virtual_clock_30hz_is_hitch_safe_and_wrap_safe() {
        let mut clk = VirtualClock30Hz::new();
        let t0 = clk.sample_at_ns(0);
        // A 5-second loading hitch must consume at most 1 virtual tick, not 150!
        let t1 = clk.sample_at_ns(5_000_000_000);
        assert_eq!(t1, t0 + 1);
        // Immediately after a hitch, a 4ms frame must not burst-advance.
        let t2 = clk.sample_at_ns(5_004_000_000);
        assert_eq!(t2, t1);

        // Wrap-around across u32::MAX must skip 0 and preserve expiration ordering.
        let near_wrap = u32::MAX - 5;
        let dl = VirtualClock30Hz::deadline_from(near_wrap, 10);
        assert_eq!(dl, 4);
        assert!(!VirtualClock30Hz::is_expired(near_wrap, dl));
        assert!(!VirtualClock30Hz::is_expired(4, dl));
        assert!(VirtualClock30Hz::is_expired(5, dl));
        assert_eq!(VirtualClock30Hz::deadline_from(u32::MAX - 9, 10), 1);
    }

    #[test]
    fn detail_points_256_float_clamping_across_1_2_4_cameras() {
        assert_eq!(max_detail_points_for_cameras(0), 256);
        assert_eq!(max_detail_points_for_cameras(1), 256);
        assert_eq!(max_detail_points_for_cameras(2), 128);
        assert_eq!(max_detail_points_for_cameras(4), 64);

        assert_eq!(clamp_detail_points_len(300, 1), 256);
        assert_eq!(clamp_detail_points_len(200, 2), 128);
        assert_eq!(clamp_detail_points_len(120, 4), 64);
        assert_eq!(clamp_detail_points_len(40, 4), 40);

        for (cameras, expected_cap) in [(1usize, 256usize), (2, 128), (4, 64)] {
            let mut pts: Vec<u32> = (0..300u32).collect();
            let (new_len, dropped) = trim_detail_points_in_place(&mut pts, 300, cameras);
            assert_eq!(new_len, expected_cap);
            assert_eq!(dropped, 300 - expected_cap);
            assert!(new_len * cameras <= DETAIL_POINTS_STACK_FLOATS);
            // Kept points are strictly the newest tail [dropped..300].
            assert_eq!(pts[0], dropped as u32);
            assert_eq!(pts[new_len - 1], 299);
        }
    }

    #[test]
    fn exposure_wait_uav_barrier_matches_32b_d3d12_abi_and_dispatches_vtable_slot_26() {
        assert_eq!(std::mem::size_of::<D3d12UavBarrier>(), 32);
        assert_eq!(D3d12UavBarrier::ALL_UAV.kind, 2);
        assert_eq!(D3d12UavBarrier::ALL_UAV.flags, 0);
        assert_eq!(D3d12UavBarrier::ALL_UAV.resource, 0);

        static CAPTURED_CALLS: AtomicU64 = AtomicU64::new(0);
        static CAPTURED_KIND: AtomicU64 = AtomicU64::new(0);
        static CAPTURED_NUM: AtomicU64 = AtomicU64::new(0);

        extern "system" fn mock_resource_barrier(
            _cmdlist: usize,
            num: u32,
            barriers: *const D3d12UavBarrier,
        ) {
            CAPTURED_CALLS.fetch_add(1, Ordering::SeqCst);
            CAPTURED_NUM.store(num as u64, Ordering::SeqCst);
            // SAFETY: Caller passes a valid pointer to `D3d12UavBarrier::ALL_UAV`.
            let b = unsafe { *barriers };
            CAPTURED_KIND.store(b.kind as u64, Ordering::SeqCst);
        }

        // Build a synthetic COM vtable (slot 26 = +0xD0), cmdlist, and grcContext (+0x127C8).
        let mut vtable = [0usize; 32];
        vtable[CMDLIST_RESOURCE_BARRIER_VTABLE_OFFSET / std::mem::size_of::<usize>()] =
            mock_resource_barrier as *const () as usize;
        let cmdlist: usize = vtable.as_ptr() as usize;
        let mut fake_ctx = vec![0u8; GRC_CTX_CMDLIST_OFFSET + 8];
        let cmdlist_ptr: usize = (&cmdlist as *const usize) as usize;
        fake_ctx[GRC_CTX_CMDLIST_OFFSET..GRC_CTX_CMDLIST_OFFSET + 8]
            .copy_from_slice(&cmdlist_ptr.to_le_bytes());

        // SAFETY: Synthetic null and valid contexts constructed above.
        unsafe {
            assert!(!emit_all_uav_barrier_for_ctx(0));
            assert!(emit_all_uav_barrier_for_ctx(fake_ctx.as_ptr() as usize));
        }
        assert_eq!(CAPTURED_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(CAPTURED_NUM.load(Ordering::SeqCst), 1);
        assert_eq!(CAPTURED_KIND.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn swiss_table_0x80_termination_skips_tombstones_and_halts_on_empty() {
        // Verify exact `vpsignb` bit-7 semantics: ONLY 0x80 sets bit 7!
        let mut ctrl = [0x00u8; 16];
        ctrl[0] = 0x00;
        ctrl[1] = 0x7F;
        ctrl[2] = SWISS_CTRL_DELETED; // 0xFE tombstone -> MUST NOT terminate!
        ctrl[3] = 0xFF; // sentinel -> MUST NOT terminate!
        ctrl[4] = SWISS_CTRL_EMPTY; // 0x80 -> MUST terminate!
        ctrl[15] = SWISS_CTRL_EMPTY;
        assert_eq!(swiss_match_empty_mask(&ctrl), (1 << 4) | (1 << 15));

        // Build a 4-group table where group 0 is all tombstones (0xFE), group 1 has key in slot 3,
        // and group 2 has an 0x80 empty slot.
        let mut groups = vec![SwissGroup::empty(); 4];
        groups[0].ctrl = [SWISS_CTRL_DELETED; 16];
        groups[1].ctrl = [SWISS_CTRL_DELETED; 16];
        let hash = 0x0000_002Au32; // h1 = 0 (starts at group 0), h2 = 0x2A
        groups[1].ctrl[3] = 0x2A;
        groups[1].keys[3] = 0xDEAD_BEEF;
        groups[1].values[3] = 777;
        // Group 2 remains all 0x80 (empty).

        // Existing key past a full tombstone group MUST still be found.
        assert_eq!(
            swiss_search_bounded(&groups, hash, 0xDEAD_BEEF),
            (Some(777), 2)
        );
        // Missing key probes group 0 (tombstones), group 1 (tombstones + wrong key),
        // and halts immediately on group 2 (0x80 empty) without wrapping to group 3!
        assert_eq!(swiss_search_bounded(&groups, hash, 0xCAFE_BABE), (None, 3));

        // Degenerate empty / non-power-of-two table must return cleanly with 0 probes.
        assert_eq!(swiss_search_bounded(&[], hash, 1), (None, 0));
        assert_eq!(
            swiss_search_bounded(&[SwissGroup::empty(); 3], hash, 1),
            (None, 0)
        );

        // Full tombstone table with NO 0x80 slots still terminates cleanly after `group_count` probes.
        let mut all_tomb = vec![SwissGroup::empty(); 4];
        for g in &mut all_tomb {
            g.ctrl = [SWISS_CTRL_DELETED; 16];
        }
        assert_eq!(swiss_search_bounded(&all_tomb, hash, 0x1234), (None, 4));
    }

    #[test]
    fn draw_search_pic_stub_fits_relay_and_targets_exact_loop_and_epilogue() {
        assert!(DRAW_SEARCH_EMPTY_STUB.len() <= 48);
        // Return address pushed by `call` at +0x050E_B9D1 is +0x050E_B9D6.
        let ret_rva = DRAW_SEARCH_INC_JMP_RVA + 5;
        let cont_sub =
            u32::from_le_bytes(DRAW_SEARCH_EMPTY_STUB[0x21..0x25].try_into().unwrap()) as usize;
        let exit_sub =
            u32::from_le_bytes(DRAW_SEARCH_EMPTY_STUB[0x2A..0x2E].try_into().unwrap()) as usize;
        assert_eq!(ret_rva - cont_sub, DRAW_SEARCH_LOOP_ANCHOR_RVA);
        assert_eq!(ret_rva - exit_sub, DRAW_SEARCH_EPILOGUE_RVA);
        // `jnz +0x0B` at 0x19..0x1B must land on `not_found` at 0x26.
        assert_eq!(0x1B + DRAW_SEARCH_EMPTY_STUB[0x1A] as usize, 0x26);
        assert_eq!(DRAW_SEARCH_EMPTY_STUB[0x25], 0xC3);
        assert_eq!(DRAW_SEARCH_EMPTY_STUB[0x2E], 0xC3);
    }

    #[test]
    fn script_time_scales_accurately_across_30_60_120_240_fps_and_edge_cases() {
        assert_eq!(scale_frames_30hz_to_dt(100, 1.0 / 30.0), 100);
        assert_eq!(scale_frames_30hz_to_dt(100, 1.0 / 60.0), 200);
        assert_eq!(scale_frames_30hz_to_dt(100, 1.0 / 120.0), 400);
        assert_eq!(scale_frames_30hz_to_dt(100, 1.0 / 240.0), 800);
        assert_eq!(scale_frames_30hz_to_dt(1, 1.0 / 30.0), 1);
        assert_eq!(scale_frames_30hz_to_dt(1, 1.0 / 60.0), 2);
        assert_eq!(scale_frames_30hz_to_dt(1, 1.0 / 120.0), 4);
        assert_eq!(scale_frames_30hz_to_dt(1, 1.0 / 240.0), 8);
        // Zero and non-finite inputs fail safe.
        assert_eq!(scale_frames_30hz_to_dt(0, 1.0 / 120.0), 0);
        assert_eq!(scale_frames_30hz_to_dt(45, 0.0), 45);
        assert_eq!(scale_frames_30hz_to_dt(45, -0.016), 45);
        assert_eq!(scale_frames_30hz_to_dt(45, f32::NAN), 45);
        assert_eq!(scale_frames_30hz_to_dt(45, f32::INFINITY), 45);
    }

    #[test]
    fn script_vm_cipher_and_load_static_patch_roundtrip() {
        // Retail multiplicative inverse proof: (op * 0x843D) * 0x3315 == op (mod 65536).
        assert_eq!(SCR_OP_ENCODE_MUL.wrapping_mul(SCR_OP_DECODE_MUL), 1);
        assert_eq!(SCR_ARG_ENCODE_MUL.wrapping_mul(SCR_ARG_DECODE_MUL), 1);
        for op in [
            0x0000u16,
            0x002D,
            0x002E,
            SCR_OP_LOAD_STATIC_U32,
            SCR_OP_NOP,
            0xFFFF,
        ] {
            assert_eq!(decode_scr_opcode(encode_scr_opcode(op)), op);
        }
        // Verified retail encoded opcode for `LOAD_STATIC_U32` (0x01C7) is 0x086B.
        assert_eq!(encode_scr_opcode(SCR_OP_LOAD_STATIC_U32), 0x086B);

        // Verify operand byte roundtrip across all 12 key positions.
        for idx in 0..12 {
            for b in [0x00u8, 0x01, 0x5A, 0x80, 0xFF] {
                assert_eq!(
                    decode_scr_operand_byte(encode_scr_operand_byte(b, idx), idx),
                    b
                );
            }
        }

        // Verify 9-byte patch synthesis (7B LOAD_STATIC_U32 + 2B NOP) decodes cleanly.
        let patch = build_script_time_patch(9, 0x0000_0120, true).unwrap();
        assert_eq!(patch.len(), 9);
        assert_eq!(
            decode_scr_opcode(u16::from_le_bytes([patch[0], patch[1]])),
            SCR_OP_LOAD_STATIC_U32
        );
        assert_eq!(decode_scr_operand_byte(patch[2], 0), 0);
        let dec_off = u32::from_le_bytes([
            decode_scr_operand_byte(patch[3], 1),
            decode_scr_operand_byte(patch[4], 2),
            decode_scr_operand_byte(patch[5], 3),
            decode_scr_operand_byte(patch[6], 4),
        ]);
        assert_eq!(dec_off, 0x0000_0120);
        assert_eq!(
            decode_scr_opcode(u16::from_le_bytes([patch[7], patch[8]])),
            SCR_OP_NOP
        );
        // Odd remainder or too short must fail closed (`None`).
        assert!(build_script_time_patch(6, 0, true).is_none());
        assert!(build_script_time_patch(8, 0, true).is_none());
    }

    #[test]
    fn parse_script_time_rules_validates_syntax_and_length() {
        let rules = parse_script_time_rules(
            "0x12345678:0x40:60:01020304050607; invalid; 0xAABB:0x10:30:010203040506",
        );
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].program_hash, 0x1234_5678);
        assert_eq!(rules[0].code_offset, 0x40);
        assert_eq!(rules[0].base_frames_30hz, 60);
        assert_eq!(rules[0].expected_bytes, vec![1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn static_layout_growth_and_has_timed_out_prologue_are_overflow_and_branch_safe() {
        // Defect 3 regression: near-u32::MAX sizes must return None instead of rounding down.
        assert_eq!(compute_grown_static_layout(0, 1), Some((0, 4)));
        assert_eq!(compute_grown_static_layout(5, 2), Some((8, 16)));
        assert_eq!(
            compute_grown_static_layout(0xFFFF_FFF8, 1),
            Some((0xFFFF_FFF8, 0xFFFF_FFFC))
        );
        assert_eq!(compute_grown_static_layout(0xFFFF_FFFC, 1), None);
        assert_eq!(compute_grown_static_layout(0xFFFF_FFFD, 1), None);
        assert_eq!(compute_grown_static_layout(0xFFFF_FFFE, 1), None);
        assert_eq!(compute_grown_static_layout(0xFFFF_FFFF, 1), None);
        assert_eq!(compute_grown_static_layout(0x10, usize::MAX), None);
        assert_eq!(
            compute_grown_static_layout(0x10, (u32::MAX as usize) / 4 + 1),
            None
        );

        // Defect 1 regression: `EXT_ALLOC_HAS_TIMED_OUT_FN.entry` must stay strictly branch-free
        // (`push rsi; sub rsp, 0x20`, 5 bytes) while the 11-byte head anchor retains `74 23`.
        assert_eq!(
            EXT_ALLOC_HAS_TIMED_OUT_FN.entry,
            &[0x56, 0x48, 0x83, 0xEC, 0x20]
        );
        assert!(EXT_ALLOC_HAS_TIMED_OUT_HEAD_ANCHOR.starts_with(EXT_ALLOC_HAS_TIMED_OUT_FN.entry));
        assert_eq!(&EXT_ALLOC_HAS_TIMED_OUT_HEAD_ANCHOR[9..11], &[0x74, 0x23]);
    }

    #[test]
    fn byte_verification_fails_closed_without_mutating_image() {
        let mut fake_code = vec![0x90u8; 64];
        let snapshot = fake_code.clone();
        let img = TitleImage::new(fake_code.as_mut_ptr() as usize);

        // Mismatched bytes must return false and leave the buffer untouched.
        // SAFETY: `fake_code` is a live 64-byte slice.
        unsafe {
            assert!(!verify_bytes(img, 0, &[0x41, 0x57, 0x41, 0x56]));
            assert!(verify_bytes(img, 0, &[0x90, 0x90, 0x90, 0x90]));
        }
        assert!(!install_detail_points_with_site(
            img,
            Some(DetailPointsSite {
                rva: 8,
                expected_bytes: &[0xDE, 0xAD, 0xBE, 0xEF],
            })
        ));
        assert!(!install_detail_points_with_site(img, None));
        assert_eq!(fake_code, snapshot);
    }

    #[test]
    fn toggle_parser_handles_default_on_and_opt_out_values() {
        assert!(parse_toggle_env(None));
        assert!(parse_toggle_env(Some(OsStr::new("1"))));
        assert!(parse_toggle_env(Some(OsStr::new("true"))));
        assert!(!parse_toggle_env(Some(OsStr::new("0"))));
        assert!(!parse_toggle_env(Some(OsStr::new("off"))));
        assert!(!parse_toggle_env(Some(OsStr::new("FALSE"))));
    }

    #[cfg(windows)]
    #[test]
    fn call_site_rollback_restores_exact_original_bytes_on_rwx_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        extern "system" fn dummy_callee() {}

        // SAFETY: Allocates an isolated 4 KiB RWX page strictly for testing patch + rollback.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!page.is_null());
            let orig = [0xE8u8, 0x11, 0x22, 0x33, 0x44];
            std::ptr::copy_nonoverlapping(orig.as_ptr(), page.add(0x40), 5);
            let img = TitleImage::new(page as usize);
            let site = CallSite {
                rva: 0x40,
                bytes: orig,
            };

            img.install_call_site(&site, dummy_callee as *const () as usize)
                .expect("call_site patch must succeed on RWX page");
            let mut patched = [0u8; 5];
            patched.copy_from_slice(img.code_slice(0x40, 5));
            assert_ne!(patched, orig);

            rollback_span(img, 0x40, &patched, &orig, "unit_test_site");
            assert_eq!(img.code_slice(0x40, 5), &orig);

            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    /// Optional read-only PE byte verification against the retail title binary when
    /// `PEGASUS_RETAIL_EXE` is set in the environment (skips cleanly when unset).
    #[test]
    fn optional_readonly_retail_pe_high_fps_byte_verification() {
        let Ok(exe_path) = std::env::var("PEGASUS_RETAIL_EXE") else {
            return;
        };
        let pe = std::fs::read(&exe_path).expect("failed to read PEGASUS_RETAIL_EXE");
        assert!(pe.len() > 0x400 && &pe[0..2] == b"MZ");
        let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
        assert_eq!(&pe[pe_off..pe_off + 4], b"PE\0\0");
        let n_sec = u16::from_le_bytes(pe[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
        let opt_sz = u16::from_le_bytes(pe[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
        let sec_base = pe_off + 24 + opt_sz;

        let rva_to_off = |rva: usize| -> usize {
            for i in 0..n_sec {
                let s = sec_base + i * 40;
                let vsize = u32::from_le_bytes(pe[s + 8..s + 12].try_into().unwrap()) as usize;
                let vaddr = u32::from_le_bytes(pe[s + 12..s + 16].try_into().unwrap()) as usize;
                let rsize = u32::from_le_bytes(pe[s + 16..s + 20].try_into().unwrap()) as usize;
                let rptr = u32::from_le_bytes(pe[s + 20..s + 24].try_into().unwrap()) as usize;
                if rva >= vaddr && rva < vaddr + vsize.max(rsize) {
                    return rptr + (rva - vaddr);
                }
            }
            panic!("RVA {rva:#x} not found in PE sections");
        };

        let checks: &[(&str, usize, &[u8])] = &[
            (
                "EXT_ALLOC_REQUEST_FN",
                EXT_ALLOC_REQUEST_FN.rva,
                EXT_ALLOC_REQUEST_FN.entry,
            ),
            (
                "EXT_ALLOC_REQUEST_ANCHOR",
                EXT_ALLOC_REQUEST_ANCHOR_RVA,
                &EXT_ALLOC_REQUEST_ANCHOR,
            ),
            (
                "EXT_ALLOC_HAS_TIMED_OUT_FN",
                EXT_ALLOC_HAS_TIMED_OUT_FN.rva,
                EXT_ALLOC_HAS_TIMED_OUT_FN.entry,
            ),
            (
                "EXT_ALLOC_HAS_TIMED_OUT_HEAD_ANCHOR",
                EXT_ALLOC_HAS_TIMED_OUT_FN.rva,
                &EXT_ALLOC_HAS_TIMED_OUT_HEAD_ANCHOR,
            ),
            (
                "EXT_ALLOC_HAS_TIMED_OUT_ANCHOR",
                EXT_ALLOC_HAS_TIMED_OUT_ANCHOR_RVA,
                &EXT_ALLOC_HAS_TIMED_OUT_ANCHOR,
            ),
            (
                "EXT_ALLOC_IS_LOADED",
                EXT_ALLOC_IS_LOADED_RVA,
                &EXT_ALLOC_IS_LOADED_ANCHOR,
            ),
            (
                "EXT_ALLOC_CANCEL",
                EXT_ALLOC_CANCEL_RVA,
                &EXT_ALLOC_CANCEL_ANCHOR,
            ),
            (
                "AVG_LUM_CLEAR_ANCHOR",
                AVG_LUM_CLEAR_ANCHOR_RVA,
                &AVG_LUM_CLEAR_ANCHOR,
            ),
            (
                "AVG_LUM_CLEAR_CALL",
                AVG_LUM_CLEAR_CALL.rva,
                &AVG_LUM_CLEAR_CALL.bytes,
            ),
            (
                "AVG_LUM_COUNT_ANCHOR",
                AVG_LUM_COUNT_ANCHOR_RVA,
                &AVG_LUM_COUNT_ANCHOR,
            ),
            (
                "AVG_LUM_COUNT_CALL",
                AVG_LUM_COUNT_CALL.rva,
                &AVG_LUM_COUNT_CALL.bytes,
            ),
            (
                "AVG_LUM_AVG_CALL",
                AVG_LUM_AVG_CALL_RVA,
                &AVG_LUM_AVG_CALL_BYTES,
            ),
            (
                "GRC_CONTEXT_DISPATCH_ANCHOR",
                GRC_CONTEXT_DISPATCH_ANCHOR_RVA,
                &GRC_CONTEXT_DISPATCH_ANCHOR,
            ),
            ("DRAW_SEARCH_FN", DRAW_SEARCH_FN.rva, DRAW_SEARCH_FN.entry),
            (
                "DRAW_SEARCH_LOOP_ANCHOR",
                DRAW_SEARCH_LOOP_ANCHOR_RVA,
                &DRAW_SEARCH_LOOP_ANCHOR,
            ),
            (
                "DRAW_SEARCH_EPILOGUE",
                DRAW_SEARCH_EPILOGUE_RVA,
                &DRAW_SEARCH_EPILOGUE_ANCHOR,
            ),
            (
                "DRAW_SEARCH_INC_JMP",
                DRAW_SEARCH_INC_JMP_RVA,
                &DRAW_SEARCH_INC_JMP_BYTES,
            ),
            (
                "SCR_PROGRAM_LINK_FN",
                SCR_PROGRAM_LINK_FN.rva,
                SCR_PROGRAM_LINK_FN.entry,
            ),
            (
                "SCR_PROGRAM_LINK_STAT_ANCHOR",
                SCR_PROGRAM_LINK_STAT_ANCHOR_RVA,
                &SCR_PROGRAM_LINK_STAT_ANCHOR,
            ),
            (
                "SCR_PROGRAM_DTOR_FN",
                SCR_PROGRAM_DTOR_FN.rva,
                SCR_PROGRAM_DTOR_FN.entry,
            ),
            (
                "SCR_PROGRAM_DTOR_ANCHOR",
                SCR_PROGRAM_DTOR_ANCHOR_RVA,
                &SCR_PROGRAM_DTOR_ANCHOR,
            ),
            (
                "FW_TIMER_UPDATE_FN",
                FW_TIMER_UPDATE_FN.rva,
                FW_TIMER_UPDATE_FN.entry,
            ),
            (
                "FW_TIMER_TICK_TS_ANCHOR",
                FW_TIMER_TICK_TS_ANCHOR_RVA,
                &FW_TIMER_TICK_TS_ANCHOR,
            ),
        ];

        for &(label, rva, expected) in checks {
            let off = rva_to_off(rva);
            assert_eq!(
                &pe[off..off + expected.len()],
                expected,
                "retail PE byte mismatch at {label} (+{rva:#x})"
            );
        }
    }
}
