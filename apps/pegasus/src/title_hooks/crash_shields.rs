//! Seven Byte-Verified RAGE Engine Crash-Prevention Shields (`game_scarlett_master.exe`).
//!
//! Each shield verifies its exact retail instruction anchors and prologues before
//! patching a single byte, skipping cleanly with a warning on any mismatch.
//! Disable all shields via `PEGASUS_CRASH_SHIELDS=0` for diagnostics.
//!
//! 1. **Visible Object List Bounds Guard (`+0x025E_6310`):** Prevents dense city /
//!    Ultra LOD frames from overflowing the 47,500-entry record array (`0x0940_BFF0`)
//!    into the adjacent atomic cursor (`0x0957_F170`) or exceeding the 5,500-batch cap.
//! 2. **48-Byte Draw-Record Pool Expansion + 16-Bit Wrap (`0xFFE0`) & Exhaustion
//!    Shield (`+0x00CC_8170` / `+0x04F3_FAD0` / `+0x04F3_FC13`):** Expands the pool
//!    safely below both the `0xFFE0` 16-bit wrap limit and `0x5FFFFF` constructor cap
//!    (respecting graphics heap headroom `[0x077A_EB18]`), and shields `+0x04F3_FAD0`
//!    from falling through to `vmovups [0 + 0x10], ymm0` at `+0x04F3_FC13` on exhaustion.
//! 3. **Frame-Context (`+0x008F_65B0` / `+0x008F_67E7`) & Startup Frame-Pool
//!    (`+0x0003_1E30` / `+0x0003_1F50`, `+0x0003_202C`) `int3` Yield Guards:**
//!    Yields cleanly until slots or linear frame heaps reset instead of trapping on
//!    deliberate `int3` instructions under transient stalls or startup races.
//! 4. **Script VM Null-Object (`+0x03DE_5CEA`, `+0x053F_3510`) & Handle-Cleanup
//!    (`+0x03DE_5028` / `+0x03DE_5030`) Guards:** Intercepts null/despawned entity and
//!    handle dereferences cleanly without faulting the script VM thread.
//! 5. **Entity & Model-Key Invalid-Slot OOB Guard (`+0x0516_2130`, `+0x0007_38C0`):**
//!    Guards invalid `0x1FFFF` handle slots, null entities, and uninitialized component
//!    index tables before indexed `word ptr [r9 + 2*rax]` lookups (`fix_no_model_key`).
//! 6. **`ExternalAlloc_AllocEntry` Null-Pointer Deref Guard (`+0x023D_5E44`):**
//!    Fixes a retail branch bug (`je +7` skips `[rcx] = 0` then falls directly into
//!    `mov [rcx + 8], rsi; mov [rcx + 0x10], bl`) via a 24-byte PIC `call_stub`
//!    skipping all three writes whenever `rcx < 0x10000` (`fix_empty_request`).
//! 7. **`scrThread::ResetFrames` Unwind Bounds Guard (`+0x03DE_1CF0`):**
//!    Fixes a retail double-reset / empty-stack crash where `[this + 0x40] == 0` and
//!    `[this + 0x48] == 0` fails `cmp rcx, [rax - 0x38]` and writes zero to `0x30`
//!    in an unbounded backward loop (`fix_script_end`).
//!
//! ## Phase 5A 12-Class Retail Crash-Shield Audit Matrix
//!
//! | Failure Class          | Status          | Verified Coverage / Disposition |
//! |------------------------|-----------------|---------------------------------|
//! | `fix_no_model_key`     | **Protected**   | Shield 5 (`+0x0516_2130`, `+0x0007_38C0`) |
//! | `fix_empty_request`    | **Protected**   | Shield 6 (`+0x023D_5E44` PIC `call_stub`) |
//! | `fix_record_sets`      | **Protected**   | Shields 1 & 2 (`+0x025E_6310`, `+0x00CC_8170`, `+0x04F3_FAD0`) |
//! | `fix_script_end`       | **Protected**   | Shields 4 & 7 (`+0x03DE_5CEA`, `+0x053F_3510`, `+0x03DE_5028`, `+0x03DE_1CF0`) |
//! | `fix_rain_fog`         | **Protected**   | `rendering::rain_height_range` (`+0x0200_E050`, `+0x0359_DEFD`, `+0x0359_DF10`) |
//! | `fix_reflections_reset`| **Protected**   | `rendering::gi_ultra_and_sr_control` (`+0x0358_D170`, `+0x01EE_A9E0`, `+0x01EE_7BC0`) |
//! | `fix_broken_halves`    | **Audited**     | Fail-closed (0 speculative bytes); awaiting live crash/Ghidra retail RVA isolation |
//! | `fix_missing_part`     | **Audited**     | Fail-closed (0 speculative bytes); awaiting live crash/Ghidra retail RVA isolation |
//! | `fix_late_unsubscribe` | **Audited**     | Fail-closed (0 speculative bytes); awaiting live crash/Ghidra retail RVA isolation |
//! | `fix_reset_pass`       | **Audited**     | Fail-closed (0 speculative bytes); awaiting live crash/Ghidra retail RVA isolation |
//! | `fix_menu_idle`        | **Audited**     | Fail-closed (0 speculative bytes); awaiting live crash/Ghidra retail RVA isolation |
//! | `fix_vehicle_buffers`  | **Audited**     | Fail-closed (0 speculative bytes); awaiting live crash/Ghidra retail RVA isolation |

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use pegasus_game::hooks::{CrashShields as CrashShieldsSpec, Function};

use crate::title_mem::{TitleImage, TrampolineSlot};

/// Multi-thread race safety margin before slot `47,500` in the visible object array.
const VISIBLE_RECORD_MARGIN_SLOTS: usize = 16;
/// Safe upper record count preventing BOTH 16-bit (`0xFFE0`) index/capacity wrap and
/// the retail `0x5FFFFF` (`6,291,455 B` = `131,071` records) constructor ceiling.
const SAFE_MAX_DRAW_RECORDS: u32 = 0xFFE0;
/// Maximum `SwitchToThread` retries when the 48-byte draw-record pool is momentarily empty.
const DRAW_RECORD_EMPTY_RETRIES: u32 = 64;
/// Number of cache-line-aligned fallback scratch draw records (power of 2) used only if
/// the 48-byte pool stays exhausted after retries, preventing `+0x04F3_FC13` null-deref.
const SCRATCH_DRAW_RECORD_SLOTS: usize = 16;
/// Sentinel indicating empty lock-free 48-byte draw-record pool (`head & 0x1FFFF == 0x1FFFF`).
const DRAW_RECORD_EMPTY_SENTINEL: u64 = 0x1_FFFF;
/// Sentinel indicating exhausted frame-context pool (`*(u32*)(pool + 0x20) == 0x1FFFE`).
const FRAME_CTX_EMPTY_SENTINEL: u32 = 0x1_FFFE;
/// Minimum headroom (bytes) reserved on top of requested size in linear frame pools before
/// allowing `+0x0003_1E30` to run (covers up to 256-byte alignment padding).
const FRAME_POOL_ALIGN_HEADROOM: u32 = 256;
/// Bounded wait ceiling (ms) for `int3` yield guards so transient stalls recover cleanly
/// without ever causing an unbounded deadlock.
const YIELD_GUARD_MAX_WAIT_MS: u64 = 50;

/// Position-independent x86-64 stub for Script VM `+0x03DE_5CEA` (replaces 6 bytes
/// `49 8B 3F 48 89 F9`: `mov rdi, [r15]; mov rcx, rdi`).
///
/// ```asm
/// xor edi, edi              ; 31 FF
/// cmp r15, 0x10000          ; 49 81 FF 00 00 01 00
/// jb  +3                    ; 72 03  (skip load if r15 is null/invalid)
/// mov rdi, qword ptr [r15]  ; 49 8B 3F
/// mov rcx, rdi              ; 48 89 F9
/// ret                       ; C3
/// ```
pub(crate) const SCRIPT_NULL_OBJ_STUB: [u8; 18] = [
    0x31, 0xFF, // xor edi, edi
    0x49, 0x81, 0xFF, 0x00, 0x00, 0x01, 0x00, // cmp r15, 0x10000
    0x72, 0x03, // jb +3
    0x49, 0x8B, 0x3F, // mov rdi, [r15]
    0x48, 0x89, 0xF9, // mov rcx, rdi
    0xC3, // ret
];

/// Position-independent x86-64 stub for Script VM `+0x03DE_5028` (replaces 10 bytes
/// `49 8B 4D 00 48 8B 51 F8 8B 12`: `mov rcx, [r13]; mov rdx, [rcx-8]; mov edx, [rdx]`,
/// covering the null-handle dereference `mov edx, [rdx]` at `+0x03DE_5030`).
///
/// ```asm
/// cmp r13, 0x10000          ; 49 81 FD 00 00 01 00  (0x00..0x07)
/// jb  zero_ret              ; 72 1D                 (0x07..0x09 -> 0x26)
/// mov rcx, qword ptr [r13]  ; 49 8B 4D 00           (0x09..0x0D)
/// cmp rcx, 0x10000          ; 48 81 F9 00 00 01 00  (0x0D..0x14)
/// jb  zero_ret              ; 72 10                 (0x14..0x16 -> 0x26)
/// mov rdx, qword ptr [rcx-8]; 48 8B 51 F8           (0x16..0x1A)
/// cmp rdx, 0x10000          ; 48 81 FA 00 00 01 00  (0x1A..0x21)
/// jb  zero_ret              ; 72 03                 (0x21..0x23 -> 0x26)
/// mov edx, dword ptr [rdx]  ; 8B 12                 (0x23..0x25)
/// ret                       ; C3                    (0x25..0x26)
/// zero_ret:
/// xor edx, edx              ; 31 D2                 (0x26..0x28)
/// ret                       ; C3                    (0x28..0x29)
/// ```
pub(crate) const SCRIPT_HANDLE_DEREF_STUB: [u8; 41] = [
    0x49, 0x81, 0xFD, 0x00, 0x00, 0x01, 0x00, // cmp r13, 0x10000
    0x72, 0x1D, // jb zero_ret
    0x49, 0x8B, 0x4D, 0x00, // mov rcx, [r13]
    0x48, 0x81, 0xF9, 0x00, 0x00, 0x01, 0x00, // cmp rcx, 0x10000
    0x72, 0x10, // jb zero_ret
    0x48, 0x8B, 0x51, 0xF8, // mov rdx, [rcx - 8]
    0x48, 0x81, 0xFA, 0x00, 0x00, 0x01, 0x00, // cmp rdx, 0x10000
    0x72, 0x03, // jb zero_ret
    0x8B, 0x12, // mov edx, [rdx]
    0xC3, // ret
    0x31, 0xD2, // xor edx, edx
    0xC3, // ret
];

struct VisibleObjLayout {
    records_limit_addr: usize,
    records_cursor_addr: usize,
    batches_count_addr: usize,
    batches_cap: u32,
}

struct DrawRecordLayout {
    gfx_heap_limit_addr: usize,
    pool_ptr_addr: usize,
    default_template_addr: usize,
    record_stride: usize,
}

struct FrameYieldLayout {
    frame_ctx_pool_addr: usize,
    frame_heaps_state_addr: usize,
    frame_heap_count: usize,
}

#[repr(C, align(64))]
struct ScratchDrawRecord([u8; 64]);

static mut SCRATCH_DRAW_RECORDS: [ScratchDrawRecord; SCRATCH_DRAW_RECORD_SLOTS] =
    [const { ScratchDrawRecord([0u8; 64]) }; SCRATCH_DRAW_RECORD_SLOTS];
static SCRATCH_DRAW_CURSOR: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_TEMPLATE_READY: AtomicBool = AtomicBool::new(false);

static VISIBLE_LAYOUT: OnceLock<VisibleObjLayout> = OnceLock::new();
static DRAW_RECORD_LAYOUT: OnceLock<DrawRecordLayout> = OnceLock::new();
static FRAME_YIELD_LAYOUT: OnceLock<FrameYieldLayout> = OnceLock::new();

static VISIBLE_PUSH_ORIG: TrampolineSlot = TrampolineSlot::empty();
static DRAW_CFG_INIT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static DRAW_ALLOC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FRAME_CTX_ALLOC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FRAME_POOL_ALLOC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SCRIPT_LOOKUP_ORIG: TrampolineSlot = TrampolineSlot::empty();
static MODEL_COMP_LOOKUP_ORIG: TrampolineSlot = TrampolineSlot::empty();
static ENTITY_COMP_LOOKUP_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SCR_RESET_FRAMES_ORIG: TrampolineSlot = TrampolineSlot::empty();
static COMP_STORE_BASE_ADDR: AtomicUsize = AtomicUsize::new(0);

static STAT_VISIBLE_DROPS: AtomicU64 = AtomicU64::new(0);
static STAT_DRAW_RECORD_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_FRAME_CTX_YIELDS: AtomicU64 = AtomicU64::new(0);
static STAT_FRAME_POOL_YIELDS: AtomicU64 = AtomicU64::new(0);
static STAT_SCRIPT_NULL_LOOKUPS: AtomicU64 = AtomicU64::new(0);
static STAT_MODEL_KEY_GUARDS: AtomicU64 = AtomicU64::new(0);
static STAT_SCR_RESET_UNWIND_GUARDS: AtomicU64 = AtomicU64::new(0);

// === Phase 5A Verified Retail Constants for Shields 5–7 ===

// Shield 5 (`fix_no_model_key`): Component-store lookups (`0x14ABBF3B0`, stride `0x238`).
const COMP_STORE_BASE_RVA: usize = 0x0ABB_F3B0;
const COMP_STORE_STRIDE: usize = 0x238;
const COMP_STORE_ROW_STRIDE_OFF: usize = 0x14;
const COMP_STORE_INDEX_TABLE_OFF: usize = 0x20;
const COMP_STORE_STORAGE_TABLE_OFF: usize = 0x30;
const COMP_STORE_MODEL_ID_OFF: usize = 0x60;
const COMP_STORE_ENTITY_ID_OFF: usize = 0x79;
const ENTITY_HANDLE_OFF: usize = 0x9C;
/// Invalid 17-bit entity/model slot sentinel in RAGE component handles (`handle & 0x1FFFF`).
pub(crate) const INVALID_COMPONENT_SLOT: u32 = 0x1_FFFF;

const GET_MODEL_COMPONENT_FN: Function = Function {
    rva: 0x0516_2130,
    entry: &[
        0xB8, 0x11, 0x05, 0x00, 0x00, 0x48, 0x8D, 0x15, 0x74, 0xD2, 0xA5, 0x05,
    ],
    rip_fixups: &[8],
};
const GET_MODEL_COMPONENT_ANCHOR_RVA: usize = 0x0516_2162;
const GET_MODEL_COMPONENT_ANCHOR: [u8; 16] = [
    0x81, 0xE1, 0xFF, 0xFF, 0x01, 0x00, 0x4C, 0x8B, 0x4A, 0x20, 0x0F, 0xAF, 0xC1, 0x44, 0x01, 0xC0,
];

const GET_ENTITY_COMPONENT_FN: Function = Function {
    rva: 0x0007_38C0,
    entry: &[
        0x56, 0x44, 0x8B, 0x81, 0x9C, 0x00, 0x00, 0x00, 0xB8, 0x11, 0x05, 0x00, 0x00, 0x48, 0x89,
        0xCA,
    ],
    rip_fixups: &[],
};
const GET_ENTITY_COMPONENT_ANCHOR_RVA: usize = 0x0007_38FD;
const GET_ENTITY_COMPONENT_ANCHOR: [u8; 20] = [
    0x45, 0x89, 0xC2, 0x4C, 0x8B, 0x59, 0x20, 0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x01, 0x00, 0x41, 0x0F,
    0xAF, 0xC2, 0x44, 0x01,
];

// Shield 6 (`fix_empty_request`): `ExternalAlloc_AllocEntry` (`+0x023D_5E44`) null-deref fix.
const EXT_ALLOC_ENTRY_NULL_SITE_RVA: usize = 0x023D_5E44;
const EXT_ALLOC_ENTRY_NULL_SITE_BYTES: [u8; 19] = [
    0x48, 0x85, 0xC9, 0x74, 0x07, 0x48, 0xC7, 0x01, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0x71, 0x08,
    0x88, 0x59, 0x10,
];

/// Position-independent 24-byte stub replacing `+0x023D_5E44..+0x023D_5E57`.
///
/// Retail executes `test rcx, rcx; je +7; mov [rcx], 0` and falls straight into
/// `mov [rcx + 8], rsi; mov [rcx + 0x10], bl` when `rcx == NULL`. This stub skips
/// all three stores whenever `rcx < 0x10000`.
pub(crate) const EXT_ALLOC_ENTRY_NULL_STUB: [u8; 24] = [
    0x48, 0x81, 0xF9, 0x00, 0x00, 0x01, 0x00, // cmp rcx, 0x10000  (0x00..0x07)
    0x72, 0x0E, // jb skip (0x07..0x09 -> 0x17)
    0x48, 0xC7, 0x01, 0x00, 0x00, 0x00, 0x00, // mov qword ptr [rcx], 0 (0x09..0x10)
    0x48, 0x89, 0x71, 0x08, // mov qword ptr [rcx + 8], rsi (0x10..0x14)
    0x88, 0x59, 0x10, // mov byte ptr [rcx + 0x10], bl (0x14..0x17)
    0xC3, // ret (0x17..0x18)
];

// Shield 7 (`fix_script_end`): `scrThread::ResetFrames` (`+0x03DE_1CF0`) unwind bounds guard.
const SCR_THREAD_STACK_BASE_OFF: usize = 0x40;
const SCR_THREAD_CUR_FRAME_OFF: usize = 0x48;
const SCR_THREAD_FRAME_STRIDE: usize = 0x38;
const SCR_THREAD_MAX_FRAMES: usize = 4096;

const SCR_THREAD_RESET_FRAMES_FN: Function = Function {
    rva: 0x03DE_1CF0,
    entry: &[
        0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x41, 0x40, 0x48, 0x89, 0xCE,
    ],
    rip_fixups: &[],
};
const SCR_THREAD_RESET_FRAMES_ANCHOR_RVA: usize = 0x03DE_1CFC;
const SCR_THREAD_RESET_FRAMES_ANCHOR: [u8; 20] = [
    0x48, 0x8B, 0x49, 0x48, 0x48, 0x8D, 0x50, 0xC8, 0x48, 0x39, 0xD1, 0x74, 0x20, 0x48, 0x83, 0xC1,
    0x38, 0x48, 0x89, 0xCA,
];

fn parse_shields_env(raw: Option<&OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            let t = s.trim();
            !(t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false"))
        }
    }
}

#[inline]
fn yield_cpu() {
    #[cfg(windows)]
    {
        // SAFETY: Win32 `SwitchToThread` takes no arguments and safely yields the quantum.
        unsafe {
            windows_sys::Win32::System::Threading::SwitchToThread();
        }
    }
    #[cfg(not(windows))]
    {
        std::thread::yield_now();
    }
}

/// Returns `true` when the visible-object list has safe headroom below both the
/// 47,500-record ceiling (with multi-thread margin) and the 5,500-batch limit.
#[inline]
pub(crate) const fn visible_list_has_headroom(
    cursor: usize,
    limit_addr: usize,
    batches: u32,
    batches_cap: u32,
) -> bool {
    cursor < limit_addr && batches < batches_cap
}

/// Computes the safely expanded 48-byte draw-record pool count:
/// - Keeps `0` untouched.
/// - Clamps counts above `0xFFE0` (`65,504` records) so neither 16-bit (`0xFFE0`) wrap
///   nor the retail `0x5FFFFF` (`131,071`-record) pool constructor ceiling can occur.
/// - Expands lower retail counts up to 2× (capped at `0xFFE0`) while ensuring additional
///   carved bytes stay within `gfx_heap_limit / 16` so `0x140CC84F6` never traps `int3`.
#[inline]
pub(crate) fn compute_safe_draw_record_count(requested_count: u32, gfx_heap_limit: u64) -> u32 {
    if requested_count == 0 {
        return 0;
    }
    if requested_count >= SAFE_MAX_DRAW_RECORDS {
        return SAFE_MAX_DRAW_RECORDS;
    }
    let desired = requested_count.saturating_mul(2).min(SAFE_MAX_DRAW_RECORDS);
    if gfx_heap_limit == 0 {
        return desired;
    }
    let max_extra_bytes = gfx_heap_limit / 16;
    let max_extra_records = (max_extra_bytes / 48).min(u32::MAX as u64) as u32;
    desired.min(requested_count.saturating_add(max_extra_records))
}

/// Returns `true` when the frame-context pool is initialized and has a free slot.
#[inline]
pub(crate) const fn frame_ctx_slot_available(pool: usize, head_lo32: u32) -> bool {
    pool >= 0x10000 && head_lo32 != FRAME_CTX_EMPTY_SENTINEL
}

/// Returns `true` when packed linear frame-pool state `(used_lo32, cap_hi32)` has
/// initialized capacity and sufficient headroom for `size + 256` bytes.
#[inline]
pub(crate) const fn frame_pool_has_headroom(packed_state: u64, size: u32) -> bool {
    let used = packed_state as u32;
    let cap = (packed_state >> 32) as u32;
    cap > 0 && cap.saturating_sub(used) >= size.saturating_add(FRAME_POOL_ALIGN_HEADROOM)
}

// === Shield 1: Visible Object List Bounds Guard (`+0x025E_6310`) ===

extern "system" fn hook_visible_push_record(entity: usize) -> u64 {
    if let Some(layout) = VISIBLE_LAYOUT.get() {
        // SAFETY: Verified `.bss` globals in mapped retail `game_scarlett_master.exe`.
        let (cursor, batches) = unsafe {
            (
                TitleImage::read_volatile::<usize>(layout.records_cursor_addr),
                TitleImage::read_volatile::<u32>(layout.batches_count_addr),
            )
        };
        if !visible_list_has_headroom(
            cursor,
            layout.records_limit_addr,
            batches,
            layout.batches_cap,
        ) {
            let dropped = STAT_VISIBLE_DROPS.fetch_add(1, Ordering::Relaxed) + 1;
            if dropped.is_power_of_two() {
                tracing::warn!(
                    dropped,
                    batches,
                    batches_cap = layout.batches_cap,
                    "crash_shields: guarded visible object list against 47,500-record / 5,500-batch overflow"
                );
            }
            return 0;
        }
    }
    // SAFETY: Matches verified 1-arg `0x1425E6310(entity)`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { VISIBLE_PUSH_ORIG.load_fn() };
    orig(entity)
}

// === Shield 2: 48-Byte Draw-Record Pool Expansion & Exhaustion Guard ===

extern "system" fn hook_draw_record_cfg_init(cfg: usize, arg2: usize, arg3: u32) -> u64 {
    if cfg >= 0x10000
        && let Some(layout) = DRAW_RECORD_LAYOUT.get()
    {
        // SAFETY: `cfg` is the live stack config struct (`+0x18` = `draw_record_count`)
        // and `gfx_heap_limit_addr` is verified `.bss` global `0x1477AEB18`.
        unsafe {
            let requested = TitleImage::read::<u32>(cfg + 0x18);
            let heap_limit = TitleImage::read_volatile::<u64>(layout.gfx_heap_limit_addr);
            let safe = compute_safe_draw_record_count(requested, heap_limit);
            if safe != requested {
                TitleImage::write::<u32>(cfg + 0x18, safe);
                tracing::info!(
                    requested,
                    adjusted = safe,
                    heap_limit_mb = heap_limit >> 20,
                    "crash_shields: tuned 48-byte draw-record pool count safely below 0xFFE0 wrap ceiling"
                );
            }
        }
    }
    // SAFETY: Matches verified 3-arg `0x140CC8170(cfg, rdx, r8d)`.
    let orig: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { DRAW_CFG_INIT_ORIG.load_fn() };
    orig(cfg, arg2, arg3)
}

extern "system" fn hook_draw_record_alloc(out_idx: *mut u32) -> *mut u8 {
    if let Some(layout) = DRAW_RECORD_LAYOUT.get() {
        // SAFETY: Verified `.bss` pool pointer `0x148F237C8`; freelist head is at `pool + 0x18`.
        let pool = unsafe { TitleImage::read_volatile::<usize>(layout.pool_ptr_addr) };
        if pool >= 0x10000 {
            let mut head = unsafe { TitleImage::read_volatile::<u64>(pool + 0x18) };
            if (head & DRAW_RECORD_EMPTY_SENTINEL) == DRAW_RECORD_EMPTY_SENTINEL {
                for _ in 0..DRAW_RECORD_EMPTY_RETRIES {
                    yield_cpu();
                    head = unsafe { TitleImage::read_volatile::<u64>(pool + 0x18) };
                    if (head & DRAW_RECORD_EMPTY_SENTINEL) != DRAW_RECORD_EMPTY_SENTINEL {
                        break;
                    }
                }
                if (head & DRAW_RECORD_EMPTY_SENTINEL) == DRAW_RECORD_EMPTY_SENTINEL {
                    let count = STAT_DRAW_RECORD_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_power_of_two() {
                        tracing::warn!(
                            count,
                            "crash_shields: 48-byte draw-record pool exhausted; returning scratch fallback to prevent +0x4F3FC13 null-deref"
                        );
                    }
                    let slot_idx = SCRATCH_DRAW_CURSOR.fetch_add(1, Ordering::Relaxed)
                        & (SCRATCH_DRAW_RECORD_SLOTS - 1);
                    let copy_len = layout.record_stride.min(64);
                    // SAFETY: Writes 48-byte retail template into an isolated cache-line-aligned
                    // fallback slot so caller writes succeed without null-dereferencing.
                    unsafe {
                        let slot_ptr = (&raw mut SCRATCH_DRAW_RECORDS[slot_idx].0).cast::<u8>();
                        if !SCRATCH_TEMPLATE_READY.load(Ordering::Acquire) {
                            SCRATCH_TEMPLATE_READY.store(true, Ordering::Release);
                        }
                        std::ptr::copy_nonoverlapping(
                            layout.default_template_addr as *const u8,
                            slot_ptr,
                            copy_len,
                        );
                        if !out_idx.is_null() {
                            out_idx.write(0);
                        }
                        return slot_ptr;
                    }
                }
            }
        }
    }
    // SAFETY: Matches verified 1-arg `0x144F3FAD0(out_idx: *mut u32) -> *mut u8`.
    let orig: extern "system" fn(*mut u32) -> *mut u8 = unsafe { DRAW_ALLOC_ORIG.load_fn() };
    orig(out_idx)
}

// === Shield 3: Frame-Context & Startup Frame-Pool `int3` Yield Guards ===

extern "system" fn hook_frame_ctx_alloc(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> usize {
    if let Some(layout) = FRAME_YIELD_LAYOUT.get() {
        let mut deadline: Option<Instant> = None;
        let mut spins = 0u32;
        loop {
            // SAFETY: Verified `.bss` pointer `0x1499AAD38`; head slot sits at `pool + 0x20`.
            let ready = unsafe {
                let pool = TitleImage::read_volatile::<usize>(layout.frame_ctx_pool_addr);
                if pool < 0x10000 {
                    false
                } else {
                    let base_ptr = TitleImage::read_volatile::<usize>(pool);
                    let head_lo = TitleImage::read_volatile::<u64>(pool + 0x20) as u32;
                    base_ptr >= 0x10000 && frame_ctx_slot_available(pool, head_lo)
                }
            };
            if ready {
                break;
            }
            let start = *deadline.get_or_insert_with(|| {
                let n = STAT_FRAME_CTX_YIELDS.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        yields = n,
                        "crash_shields: yielding in frame-context alloc to prevent +0x8F67E7 int3"
                    );
                }
                Instant::now()
            });
            if start.elapsed() >= Duration::from_millis(YIELD_GUARD_MAX_WAIT_MS) {
                break;
            }
            spins += 1;
            if spins <= 32 {
                std::hint::spin_loop();
            } else if spins <= 128 {
                yield_cpu();
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    // SAFETY: Matches verified 5-arg `0x1408F65B0` Win64 ABI.
    let orig: extern "system" fn(u64, u64, u64, u64, u64) -> usize =
        unsafe { FRAME_CTX_ALLOC_ORIG.load_fn() };
    orig(a1, a2, a3, a4, a5)
}

extern "system" fn hook_frame_pool_alloc(
    size: u64,
    from_top: u64,
    align_idx: u64,
    align_extra: u64,
    heap_idx: u64,
) -> usize {
    if let Some(layout) = FRAME_YIELD_LAYOUT.get()
        && (heap_idx as usize) < layout.frame_heap_count
    {
        let state_addr = layout.frame_heaps_state_addr + (heap_idx as usize) * 8;
        let req_size = size.min(u32::MAX as u64) as u32;
        let mut deadline: Option<Instant> = None;
        let mut spins = 0u32;
        loop {
            // SAFETY: Verified 6-element u64 array `0x1477AE340` (`used_lo32`, `cap_hi32`).
            let state = unsafe { TitleImage::read_volatile::<u64>(state_addr) };
            if frame_pool_has_headroom(state, req_size) {
                break;
            }
            let start = *deadline.get_or_insert_with(|| {
                let n = STAT_FRAME_POOL_YIELDS.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        yields = n,
                        heap_idx,
                        req_size,
                        used = state as u32,
                        cap = (state >> 32) as u32,
                        "crash_shields: yielding in frame-pool alloc to prevent +0x31F50/+0x3202C int3"
                    );
                }
                Instant::now()
            });
            if start.elapsed() >= Duration::from_millis(YIELD_GUARD_MAX_WAIT_MS) {
                break;
            }
            spins += 1;
            if spins <= 32 {
                std::hint::spin_loop();
            } else if spins <= 128 {
                yield_cpu();
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    // SAFETY: Matches verified 5-arg `0x140031E30` Win64 ABI.
    let orig: extern "system" fn(u64, u64, u64, u64, u64) -> usize =
        unsafe { FRAME_POOL_ALLOC_ORIG.load_fn() };
    orig(size, from_top, align_idx, align_extra, heap_idx)
}

// === Shield 4: Script VM Null-Object Lookup Guard (`+0x053F_3510`) ===

extern "system" fn hook_script_obj_lookup(obj: usize, a2: u32, a3: usize, a4: u32) -> u32 {
    if obj < 0x10000 {
        let n = STAT_SCRIPT_NULL_LOOKUPS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                guarded = n,
                obj = format_args!("{obj:#x}"),
                "crash_shields: guarded Script VM null-object lookup (+0x53F3510)"
            );
        }
        return u32::MAX;
    }
    // SAFETY: Matches verified 4-arg `0x1453F3510(obj, a2, a3, a4) -> u32`.
    let orig: extern "system" fn(usize, u32, usize, u32) -> u32 =
        unsafe { SCRIPT_LOOKUP_ORIG.load_fn() };
    orig(obj, a2, a3, a4)
}

fn install_visible_objects_shield(spec: &CrashShieldsSpec, img: TitleImage) -> bool {
    let v = &spec.visible_objects;
    // SAFETY: Mapped retail title `.text` before startup.
    let anchor_ok = unsafe {
        img.code_slice(v.xadd_verify_rva, v.xadd_verify_bytes.len()) == v.xadd_verify_bytes
    };
    if !anchor_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", v.xadd_verify_rva),
            "crash_shields: visible object xadd anchor mismatch; skipping Shield 1"
        );
        return false;
    }
    let limit_slots = v.records_cap.saturating_sub(VISIBLE_RECORD_MARGIN_SLOTS);
    let _ = VISIBLE_LAYOUT.set(VisibleObjLayout {
        records_limit_addr: img.rva(v.records_base_rva) + limit_slots * v.record_stride,
        records_cursor_addr: img.rva(v.records_cursor_rva),
        batches_count_addr: img.rva(v.batches_count_rva),
        batches_cap: v.batches_cap,
    });
    // SAFETY: Prologue verified inside `install_detour` before title threads start.
    match unsafe {
        img.install_detour(
            &v.push_record,
            hook_visible_push_record as *const () as usize,
            &VISIBLE_PUSH_ORIG,
        )
    } {
        Ok(()) => {
            tracing::info!(
                rva = format_args!("{:#x}", v.push_record.rva),
                records_cap = v.records_cap,
                batches_cap = v.batches_cap,
                "crash_shields: armed Shield 1 (Visible Object List Bounds Guard)"
            );
            true
        }
        Err(err) => {
            tracing::warn!(
                rva = format_args!("{:#x}", v.push_record.rva),
                "crash_shields: Shield 1 detour failed ({err})"
            );
            false
        }
    }
}

fn install_draw_record_pool_shield(spec: &CrashShieldsSpec, img: TitleImage) -> bool {
    let d = &spec.draw_record_pool;
    // SAFETY: Mapped retail title `.text` before startup.
    let anchors_ok = unsafe {
        img.code_slice(d.cfg_size_verify_rva, d.cfg_size_verify_bytes.len())
            == d.cfg_size_verify_bytes
            && img.code_slice(d.pool_max_verify_rva, d.pool_max_verify_bytes.len())
                == d.pool_max_verify_bytes
            && img.code_slice(d.crash_store_verify_rva, d.crash_store_verify_bytes.len())
                == d.crash_store_verify_bytes
    };
    if !anchors_ok {
        tracing::warn!(
            "crash_shields: 48-byte draw-record pool anchor mismatch; skipping Shield 2"
        );
        return false;
    }
    let _ = DRAW_RECORD_LAYOUT.set(DrawRecordLayout {
        gfx_heap_limit_addr: img.rva(d.gfx_heap_limit_rva),
        pool_ptr_addr: img.rva(d.pool_ptr_rva),
        default_template_addr: img.rva(d.default_template_rva),
        record_stride: d.record_stride,
    });

    let mut armed = false;
    // SAFETY: Prologue verified inside `install_detour` before title threads start.
    match unsafe {
        img.install_detour(
            &d.cfg_init,
            hook_draw_record_cfg_init as *const () as usize,
            &DRAW_CFG_INIT_ORIG,
        )
    } {
        Ok(()) => armed = true,
        Err(err) => tracing::warn!(
            rva = format_args!("{:#x}", d.cfg_init.rva),
            "crash_shields: Shield 2 cfg_init detour failed ({err})"
        ),
    }
    // SAFETY: Prologue verified inside `install_detour` before title threads start.
    match unsafe {
        img.install_detour(
            &d.alloc_record,
            hook_draw_record_alloc as *const () as usize,
            &DRAW_ALLOC_ORIG,
        )
    } {
        Ok(()) => armed = true,
        Err(err) => tracing::warn!(
            rva = format_args!("{:#x}", d.alloc_record.rva),
            "crash_shields: Shield 2 alloc_record detour failed ({err})"
        ),
    }
    if armed {
        tracing::info!(
            cfg_init = format_args!("{:#x}", d.cfg_init.rva),
            alloc_record = format_args!("{:#x}", d.alloc_record.rva),
            max_records = SAFE_MAX_DRAW_RECORDS,
            "crash_shields: armed Shield 2 (48-Byte Draw-Record Pool Expansion + 0xFFE0 Wrap & Exhaustion Guard)"
        );
    }
    armed
}

fn install_frame_yield_shield(spec: &CrashShieldsSpec, img: TitleImage) -> bool {
    let f = &spec.frame_yield;
    // SAFETY: Mapped retail title `.text` before startup.
    let (ctx_ok, pool_ok) = unsafe {
        let ctx_anchor = img.code_slice(
            f.frame_ctx_cmp_verify_rva,
            f.frame_ctx_cmp_verify_bytes.len(),
        ) == f.frame_ctx_cmp_verify_bytes
            && img.code_slice(f.frame_ctx_int3_rva, 1) == [0xCC];
        let pool_anchor = img.code_slice(f.frame_pool_int3_top_rva, 1) == [0xCC]
            && img.code_slice(f.frame_pool_int3_bottom_rva, 1) == [0xCC];
        (ctx_anchor, pool_anchor)
    };
    let _ = FRAME_YIELD_LAYOUT.set(FrameYieldLayout {
        frame_ctx_pool_addr: img.rva(f.frame_ctx_pool_rva),
        frame_heaps_state_addr: img.rva(f.frame_heaps_state_rva),
        frame_heap_count: f.frame_heap_count,
    });

    let mut armed = false;
    if ctx_ok {
        // SAFETY: Prologue verified inside `install_detour` before title threads start.
        match unsafe {
            img.install_detour(
                &f.frame_ctx_alloc,
                hook_frame_ctx_alloc as *const () as usize,
                &FRAME_CTX_ALLOC_ORIG,
            )
        } {
            Ok(()) => armed = true,
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", f.frame_ctx_alloc.rva),
                "crash_shields: Shield 3 frame_ctx_alloc detour failed ({err})"
            ),
        }
    } else {
        tracing::warn!(
            "crash_shields: Shield 3 frame-context int3 anchor mismatch; skipping +0x8F65B0"
        );
    }

    if pool_ok {
        // SAFETY: Prologue verified inside `install_detour` before title threads start.
        match unsafe {
            img.install_detour(
                &f.frame_pool_alloc,
                hook_frame_pool_alloc as *const () as usize,
                &FRAME_POOL_ALLOC_ORIG,
            )
        } {
            Ok(()) => armed = true,
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", f.frame_pool_alloc.rva),
                "crash_shields: Shield 3 frame_pool_alloc detour failed ({err})"
            ),
        }
    } else {
        tracing::warn!(
            "crash_shields: Shield 3 frame-pool int3 anchor mismatch; skipping +0x31E30"
        );
    }

    if armed {
        tracing::info!(
            frame_ctx = format_args!("{:#x}", f.frame_ctx_alloc.rva),
            frame_pool = format_args!("{:#x}", f.frame_pool_alloc.rva),
            "crash_shields: armed Shield 3 (Frame-Context & Startup Frame-Pool int3 Yield Guards)"
        );
    }
    armed
}

fn install_script_vm_shield(spec: &CrashShieldsSpec, img: TitleImage) -> bool {
    let s = &spec.script_vm;
    let mut armed = false;

    // 4a. `+0x03DE_5CEA` PIC call-stub guard (`r15 < 0x10000` -> `rdi = rcx = 0`).
    // SAFETY: Mapped retail title `.text`; byte-verified prior to `call_stub`.
    let null_obj_ok = unsafe {
        img.code_slice(s.null_obj_site_rva, s.null_obj_site_bytes.len()) == s.null_obj_site_bytes
    };
    if !null_obj_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", s.null_obj_site_rva),
            "crash_shields: Script VM null-object site mismatch; skipping +0x3DE5CEA"
        );
    } else {
        // SAFETY: Exact 6-byte site verified above; PIC stub preserves all live registers.
        match unsafe {
            pegasus_loader::call_stub(
                img.rva(s.null_obj_site_rva),
                s.null_obj_site_bytes,
                &SCRIPT_NULL_OBJ_STUB,
            )
        } {
            Ok(()) => armed = true,
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", s.null_obj_site_rva),
                "crash_shields: Script VM null-object call_stub failed ({err})"
            ),
        }
    }

    // 4b. `+0x053F_3510` lookup detour (`obj < 0x10000` -> `u32::MAX` invalid-handle sentinel).
    // SAFETY: Prologue verified inside `install_detour` before title threads start.
    match unsafe {
        img.install_detour(
            &s.null_obj_lookup,
            hook_script_obj_lookup as *const () as usize,
            &SCRIPT_LOOKUP_ORIG,
        )
    } {
        Ok(()) => armed = true,
        Err(err) => tracing::warn!(
            rva = format_args!("{:#x}", s.null_obj_lookup.rva),
            "crash_shields: Script VM lookup detour failed ({err})"
        ),
    }

    // 4c. `+0x03DE_5028` (covering `+0x03DE_5030` `mov edx, [rdx]`) handle-deref PIC call-stub.
    // SAFETY: Mapped retail title `.text`; byte-verified prior to `call_stub`.
    let handle_ok = unsafe {
        img.code_slice(s.handle_deref_site_rva, s.handle_deref_site_bytes.len())
            == s.handle_deref_site_bytes
    };
    if !handle_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", s.handle_deref_site_rva),
            "crash_shields: Script VM handle-deref site mismatch; skipping +0x3DE5028"
        );
    } else {
        // SAFETY: Exact 10-byte site verified above; PIC stub leaves `rcx` intact and zeroes `edx` on null.
        match unsafe {
            pegasus_loader::call_stub(
                img.rva(s.handle_deref_site_rva),
                s.handle_deref_site_bytes,
                &SCRIPT_HANDLE_DEREF_STUB,
            )
        } {
            Ok(()) => armed = true,
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", s.handle_deref_site_rva),
                "crash_shields: Script VM handle-deref call_stub failed ({err})"
            ),
        }
    }

    if armed {
        tracing::info!(
            null_obj = format_args!("{:#x}", s.null_obj_site_rva),
            lookup = format_args!("{:#x}", s.null_obj_lookup.rva),
            handle_deref = format_args!("{:#x}", s.handle_deref_site_rva),
            "crash_shields: armed Shield 4 (Script VM Null-Object & Handle-Cleanup Guards)"
        );
    }
    armed
}

/// Returns `true` when a RAGE component handle's 17-bit slot index is not the invalid sentinel.
#[inline]
pub(crate) const fn is_valid_component_slot(handle: u32) -> bool {
    (handle & INVALID_COMPONENT_SLOT) != INVALID_COMPONENT_SLOT
}

/// Returns `true` when `scrThread::ResetFrames` can safely execute its backward `0x38`-byte
/// frame-unwind loop (`[this + 0x48]` down to `[this + 0x40]`) without null/underflow faulting.
#[inline]
pub(crate) const fn is_valid_scr_frame_unwind(stack_base: usize, cur_frame: usize) -> bool {
    if stack_base < 0x10000 {
        return false;
    }
    if cur_frame == stack_base.wrapping_sub(SCR_THREAD_FRAME_STRIDE) {
        return true;
    }
    if cur_frame < stack_base {
        return false;
    }
    let delta = cur_frame - stack_base;
    delta.is_multiple_of(SCR_THREAD_FRAME_STRIDE)
        && (delta / SCR_THREAD_FRAME_STRIDE) < SCR_THREAD_MAX_FRAMES
}

// === Shield 5: Entity & Model-Key Invalid-Slot OOB Guard (`+0x0516_2130`, `+0x0007_38C0`) ===

extern "system" fn hook_get_model_component(handle: u32) -> usize {
    if !is_valid_component_slot(handle) {
        let n = STAT_MODEL_KEY_GUARDS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                guarded = n,
                handle = format_args!("{handle:#010x}"),
                "crash_shields: guarded invalid model-key handle (+0x5162130)"
            );
        }
        return 0;
    }
    let store_base = COMP_STORE_BASE_ADDR.load(Ordering::Acquire);
    if store_base >= 0x10000 {
        let store_id = ((handle >> 17) & 0x1F) as usize;
        let store = store_base + store_id * COMP_STORE_STRIDE;
        // SAFETY: Verified 32-entry component store array at `0x14ABBF3B0`.
        let (row_stride, comp_id, index_table, storage_table) = unsafe {
            (
                TitleImage::read::<u32>(store + COMP_STORE_ROW_STRIDE_OFF),
                TitleImage::read::<u8>(store + COMP_STORE_MODEL_ID_OFF),
                TitleImage::read::<usize>(store + COMP_STORE_INDEX_TABLE_OFF),
                TitleImage::read::<usize>(store + COMP_STORE_STORAGE_TABLE_OFF),
            )
        };
        if row_stride == 0 || comp_id == 0xFF || index_table < 0x10000 || storage_table < 0x10000 {
            return 0;
        }
    }
    // SAFETY: Matches verified 1-arg `0x145162130(handle: u32) -> usize`.
    let orig: extern "system" fn(u32) -> usize = unsafe { MODEL_COMP_LOOKUP_ORIG.load_fn() };
    orig(handle)
}

extern "system" fn hook_get_entity_component(entity: usize) -> usize {
    if entity < 0x10000 {
        let n = STAT_MODEL_KEY_GUARDS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                guarded = n,
                entity = format_args!("{entity:#x}"),
                "crash_shields: guarded null entity component lookup (+0x738C0)"
            );
        }
        return 0;
    }
    // SAFETY: Verified retail offset `[entity + 0x9C]` read unconditionally at `+0x0007_38C1`.
    let handle = unsafe { TitleImage::read::<u32>(entity + ENTITY_HANDLE_OFF) };
    if !is_valid_component_slot(handle) {
        let n = STAT_MODEL_KEY_GUARDS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                guarded = n,
                handle = format_args!("{handle:#010x}"),
                "crash_shields: guarded invalid entity-key handle (+0x738C0)"
            );
        }
        return 0;
    }
    let store_base = COMP_STORE_BASE_ADDR.load(Ordering::Acquire);
    if store_base >= 0x10000 {
        let store_id = ((handle >> 17) & 0x1F) as usize;
        let store = store_base + store_id * COMP_STORE_STRIDE;
        // SAFETY: Verified 32-entry component store array at `0x14ABBF3B0`.
        let (row_stride, comp_id, index_table) = unsafe {
            (
                TitleImage::read::<u32>(store + COMP_STORE_ROW_STRIDE_OFF),
                TitleImage::read::<u8>(store + COMP_STORE_ENTITY_ID_OFF),
                TitleImage::read::<usize>(store + COMP_STORE_INDEX_TABLE_OFF),
            )
        };
        if row_stride == 0 || comp_id == 0xFF || index_table < 0x10000 {
            return 0;
        }
    }
    // SAFETY: Matches verified 1-arg `0x1400738C0(entity: usize) -> usize`.
    let orig: extern "system" fn(usize) -> usize = unsafe { ENTITY_COMP_LOOKUP_ORIG.load_fn() };
    orig(entity)
}

// === Shield 7: `scrThread::ResetFrames` Unwind Bounds Guard (`+0x03DE_1CF0`) ===

extern "system" fn hook_scr_thread_reset_frames(thread: usize) {
    if thread < 0x10000 {
        return;
    }
    // SAFETY: Verified `scrThread` frame-stack fields `[+0x40]` (base) and `[+0x48]` (current).
    let (stack_base, cur_frame) = unsafe {
        (
            TitleImage::read::<usize>(thread + SCR_THREAD_STACK_BASE_OFF),
            TitleImage::read::<usize>(thread + SCR_THREAD_CUR_FRAME_OFF),
        )
    };
    if !is_valid_scr_frame_unwind(stack_base, cur_frame) {
        let n = STAT_SCR_RESET_UNWIND_GUARDS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                guarded = n,
                stack_base = format_args!("{stack_base:#x}"),
                cur_frame = format_args!("{cur_frame:#x}"),
                "crash_shields: guarded scrThread::ResetFrames empty/corrupt unwind (+0x3DE1CF0)"
            );
        }
        // Temporarily align `[thread + 0x48]` to `stack_base - 0x38` so retail skips the
        // crashing backward loop while still executing full TLS cleanup and restoring `[+0x48]`
        // (`0` when `stack_base == 0`, or `stack_base - 0x38` otherwise) in its epilogue.
        // SAFETY: `thread` is a live `scrThread` owned by the resetting thread.
        unsafe {
            TitleImage::write::<usize>(
                thread + SCR_THREAD_CUR_FRAME_OFF,
                stack_base.wrapping_sub(SCR_THREAD_FRAME_STRIDE),
            );
        }
    }
    // SAFETY: Matches verified 1-arg `0x143DE1CF0(thread: usize)`.
    let orig: extern "system" fn(usize) = unsafe { SCR_RESET_FRAMES_ORIG.load_fn() };
    orig(thread);
}

fn install_model_key_shield(img: TitleImage) -> bool {
    COMP_STORE_BASE_ADDR.store(img.rva(COMP_STORE_BASE_RVA), Ordering::Release);
    let mut armed = false;

    // 5a. `+0x0516_2130` (`GetModelComponent`).
    // SAFETY: Mapped retail `.text` prior to startup; body anchor verified before detour.
    let model_ok = unsafe {
        img.code_slice(
            GET_MODEL_COMPONENT_ANCHOR_RVA,
            GET_MODEL_COMPONENT_ANCHOR.len(),
        ) == GET_MODEL_COMPONENT_ANCHOR
    };
    if !model_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", GET_MODEL_COMPONENT_ANCHOR_RVA),
            "crash_shields: GetModelComponent anchor mismatch; skipping +0x5162130"
        );
    } else {
        // SAFETY: Prologue + RIP fixup verified inside `install_detour`.
        match unsafe {
            img.install_detour(
                &GET_MODEL_COMPONENT_FN,
                hook_get_model_component as *const () as usize,
                &MODEL_COMP_LOOKUP_ORIG,
            )
        } {
            Ok(()) => armed = true,
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", GET_MODEL_COMPONENT_FN.rva),
                "crash_shields: GetModelComponent detour failed ({err})"
            ),
        }
    }

    // 5b. `+0x0007_38C0` (`GetEntityComponent`).
    // SAFETY: Mapped retail `.text` prior to startup; body anchor verified before detour.
    let entity_ok = unsafe {
        img.code_slice(
            GET_ENTITY_COMPONENT_ANCHOR_RVA,
            GET_ENTITY_COMPONENT_ANCHOR.len(),
        ) == GET_ENTITY_COMPONENT_ANCHOR
    };
    if !entity_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", GET_ENTITY_COMPONENT_ANCHOR_RVA),
            "crash_shields: GetEntityComponent anchor mismatch; skipping +0x738C0"
        );
    } else {
        // SAFETY: Prologue verified inside `install_detour`.
        match unsafe {
            img.install_detour(
                &GET_ENTITY_COMPONENT_FN,
                hook_get_entity_component as *const () as usize,
                &ENTITY_COMP_LOOKUP_ORIG,
            )
        } {
            Ok(()) => armed = true,
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", GET_ENTITY_COMPONENT_FN.rva),
                "crash_shields: GetEntityComponent detour failed ({err})"
            ),
        }
    }

    if armed {
        tracing::info!(
            model_comp = format_args!("{:#x}", GET_MODEL_COMPONENT_FN.rva),
            entity_comp = format_args!("{:#x}", GET_ENTITY_COMPONENT_FN.rva),
            "crash_shields: armed Shield 5 (Entity & Model-Key Invalid-Slot OOB Guard)"
        );
    }
    armed
}

fn install_empty_request_shield(img: TitleImage) -> bool {
    // SAFETY: Mapped retail `.text`; exact 19-byte site verified before `call_stub`.
    let site_ok = unsafe {
        img.code_slice(
            EXT_ALLOC_ENTRY_NULL_SITE_RVA,
            EXT_ALLOC_ENTRY_NULL_SITE_BYTES.len(),
        ) == EXT_ALLOC_ENTRY_NULL_SITE_BYTES
    };
    if !site_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", EXT_ALLOC_ENTRY_NULL_SITE_RVA),
            "crash_shields: ExternalAlloc_AllocEntry null-site mismatch; skipping Shield 6"
        );
        return false;
    }
    // SAFETY: Exact 19-byte span verified above; 24-byte PIC stub preserves all live registers.
    match unsafe {
        pegasus_loader::call_stub(
            img.rva(EXT_ALLOC_ENTRY_NULL_SITE_RVA),
            &EXT_ALLOC_ENTRY_NULL_SITE_BYTES,
            &EXT_ALLOC_ENTRY_NULL_STUB,
        )
    } {
        Ok(()) => {
            tracing::info!(
                rva = format_args!("{:#x}", EXT_ALLOC_ENTRY_NULL_SITE_RVA),
                "crash_shields: armed Shield 6 (ExternalAlloc_AllocEntry Null-Pointer Guard)"
            );
            true
        }
        Err(err) => {
            tracing::warn!(
                rva = format_args!("{:#x}", EXT_ALLOC_ENTRY_NULL_SITE_RVA),
                "crash_shields: Shield 6 call_stub failed ({err})"
            );
            false
        }
    }
}

fn install_script_reset_unwind_shield(img: TitleImage) -> bool {
    // SAFETY: Mapped retail `.text`; unwind loop anchor verified prior to detour.
    let loop_ok = unsafe {
        img.code_slice(
            SCR_THREAD_RESET_FRAMES_ANCHOR_RVA,
            SCR_THREAD_RESET_FRAMES_ANCHOR.len(),
        ) == SCR_THREAD_RESET_FRAMES_ANCHOR
    };
    if !loop_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", SCR_THREAD_RESET_FRAMES_ANCHOR_RVA),
            "crash_shields: scrThread::ResetFrames anchor mismatch; skipping Shield 7"
        );
        return false;
    }
    // SAFETY: Prologue verified inside `install_detour`.
    match unsafe {
        img.install_detour(
            &SCR_THREAD_RESET_FRAMES_FN,
            hook_scr_thread_reset_frames as *const () as usize,
            &SCR_RESET_FRAMES_ORIG,
        )
    } {
        Ok(()) => {
            tracing::info!(
                rva = format_args!("{:#x}", SCR_THREAD_RESET_FRAMES_FN.rva),
                "crash_shields: armed Shield 7 (scrThread::ResetFrames Unwind Bounds Guard)"
            );
            true
        }
        Err(err) => {
            tracing::warn!(
                rva = format_args!("{:#x}", SCR_THREAD_RESET_FRAMES_FN.rva),
                "crash_shields: Shield 7 detour failed ({err})"
            );
            false
        }
    }
}

/// Installs all seven byte-verified RAGE engine crash-prevention shields unless disabled
/// via `PEGASUS_CRASH_SHIELDS=0`.
pub fn install(build_hash: &str, img: TitleImage) {
    if !parse_shields_env(pegasus_core::env::var_os("PEGASUS_CRASH_SHIELDS").as_deref()) {
        tracing::info!("crash_shields: disabled via PEGASUS_CRASH_SHIELDS=0");
        return;
    }
    let Some(spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.crash_shields) else {
        tracing::warn!("crash_shields: no verified crash_shields spec for this build");
        return;
    };

    let mut armed = 0u32;
    armed += u32::from(install_visible_objects_shield(&spec, img));
    armed += u32::from(install_draw_record_pool_shield(&spec, img));
    armed += u32::from(install_frame_yield_shield(&spec, img));
    armed += u32::from(install_script_vm_shield(&spec, img));
    armed += u32::from(install_model_key_shield(img));
    armed += u32::from(install_empty_request_shield(img));
    armed += u32::from(install_script_reset_unwind_shield(img));
    tracing::info!(
        armed_shields = armed,
        "crash_shields: RAGE crash-prevention shields initialized"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_list_headroom_enforces_both_record_margin_and_batch_cap() {
        let base = 0x1000_0000usize;
        let limit = base + (47_500 - VISIBLE_RECORD_MARGIN_SLOTS) * 32;
        assert!(visible_list_has_headroom(limit - 32, limit, 5_499, 5_500));
        assert!(!visible_list_has_headroom(limit, limit, 100, 5_500));
        assert!(!visible_list_has_headroom(base, limit, 5_500, 5_500));
    }

    #[test]
    fn draw_record_pool_count_expands_safely_and_blocks_16bit_wrap() {
        assert_eq!(compute_safe_draw_record_count(0, 64 << 20), 0);
        // Stock 16,384 on a 128 MiB graphics heap doubles cleanly to 32,768.
        assert_eq!(compute_safe_draw_record_count(16_384, 128 << 20), 32_768);
        // Stock 40,000 doubles capped strictly at 0xFFE0 (65,504 < 65,536 -> no 16-bit wrap!).
        assert_eq!(
            compute_safe_draw_record_count(40_000, 128 << 20),
            SAFE_MAX_DRAW_RECORDS
        );
        // Oversized input > 0xFFE0 clamps down cleanly to 0xFFE0.
        assert_eq!(
            compute_safe_draw_record_count(100_000, 128 << 20),
            SAFE_MAX_DRAW_RECORDS
        );
        // Tight graphics heap limit caps expansion so 0x140CC84F6 never traps int3.
        // 8 MiB / 16 = 524,288 B -> max 10,922 extra records.
        assert_eq!(
            compute_safe_draw_record_count(20_000, 8 << 20),
            20_000 + (524_288 / 48)
        );
    }

    #[test]
    fn frame_yield_predicates_match_retail_sentinels_and_alignment_headroom() {
        assert!(!frame_ctx_slot_available(0, 0));
        assert!(!frame_ctx_slot_available(
            0x1_0000,
            FRAME_CTX_EMPTY_SENTINEL
        ));
        assert!(frame_ctx_slot_available(0x1_0000, 42));

        // Uninitialized cap == 0 -> must wait.
        assert!(!frame_pool_has_headroom(0, 64));
        // cap = 4096, used = 3840 -> remaining = 256 < 64 + 256 -> must wait.
        let tight = (4096u64 << 32) | 3840u64;
        assert!(!frame_pool_has_headroom(tight, 64));
        // cap = 4096, used = 3000 -> remaining = 1096 >= 64 + 256 -> ready.
        let ok = (4096u64 << 32) | 3000u64;
        assert!(frame_pool_has_headroom(ok, 64));
    }

    #[test]
    fn script_vm_pic_stubs_fit_loader_relay_slot_and_encode_exact_jumps() {
        assert!(SCRIPT_NULL_OBJ_STUB.len() <= 48);
        assert!(SCRIPT_HANDLE_DEREF_STUB.len() <= 48);
        assert_eq!(*SCRIPT_NULL_OBJ_STUB.last().unwrap(), 0xC3);
        assert_eq!(*SCRIPT_HANDLE_DEREF_STUB.last().unwrap(), 0xC3);
        // Verify all 3 `jb` targets in SCRIPT_HANDLE_DEREF_STUB land exactly on `zero_ret` (offset 0x26).
        let zero_ret = 0x26usize;
        assert_eq!(0x09 + SCRIPT_HANDLE_DEREF_STUB[0x08] as usize, zero_ret);
        assert_eq!(0x16 + SCRIPT_HANDLE_DEREF_STUB[0x15] as usize, zero_ret);
        assert_eq!(0x23 + SCRIPT_HANDLE_DEREF_STUB[0x22] as usize, zero_ret);
        assert_eq!(&SCRIPT_HANDLE_DEREF_STUB[zero_ret..], &[0x31, 0xD2, 0xC3]);
    }

    #[test]
    fn phase5a_shields_predicates_and_ext_alloc_stub_are_exact() {
        // Shield 5: 0x1FFFF invalid-slot sentinel rejected across all store IDs.
        assert!(!is_valid_component_slot(0x0001_FFFF));
        assert!(!is_valid_component_slot(0xFFFF_FFFF));
        assert!(!is_valid_component_slot(0x0003_FFFF));
        assert!(is_valid_component_slot(0x0000_0000));
        assert!(is_valid_component_slot(0x0005_1234));

        // Shield 6: 24-byte PIC stub fits relay slot and jumps cleanly to `ret` at 0x17.
        assert!(EXT_ALLOC_ENTRY_NULL_STUB.len() <= 48);
        assert_eq!(0x09 + EXT_ALLOC_ENTRY_NULL_STUB[0x08] as usize, 0x17);
        assert_eq!(EXT_ALLOC_ENTRY_NULL_STUB[0x17], 0xC3);

        // Shield 7: scrThread::ResetFrames unwind bounds.
        assert!(!is_valid_scr_frame_unwind(0, 0));
        assert!(!is_valid_scr_frame_unwind(0x1000, 0x1000));
        let base = 0x0010_0000usize;
        assert!(is_valid_scr_frame_unwind(
            base,
            base - SCR_THREAD_FRAME_STRIDE
        ));
        assert!(is_valid_scr_frame_unwind(base, base));
        assert!(is_valid_scr_frame_unwind(
            base,
            base + 10 * SCR_THREAD_FRAME_STRIDE
        ));
        assert!(!is_valid_scr_frame_unwind(base, base - 0x70));
        assert!(!is_valid_scr_frame_unwind(base, base + 4));
        assert!(!is_valid_scr_frame_unwind(
            base,
            base + SCR_THREAD_MAX_FRAMES * SCR_THREAD_FRAME_STRIDE
        ));
    }

    /// Optional read-only PE byte check for Shields 5–7 when `PEGASUS_RETAIL_EXE` is set.
    #[test]
    fn optional_readonly_retail_pe_phase5a_shields_byte_verification() {
        let Ok(exe_path) = std::env::var("PEGASUS_RETAIL_EXE") else {
            return;
        };
        let pe = std::fs::read(&exe_path).expect("failed to read PEGASUS_RETAIL_EXE");
        let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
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
                "GET_MODEL_COMPONENT_FN",
                GET_MODEL_COMPONENT_FN.rva,
                GET_MODEL_COMPONENT_FN.entry,
            ),
            (
                "GET_MODEL_COMPONENT_ANCHOR",
                GET_MODEL_COMPONENT_ANCHOR_RVA,
                &GET_MODEL_COMPONENT_ANCHOR,
            ),
            (
                "GET_ENTITY_COMPONENT_FN",
                GET_ENTITY_COMPONENT_FN.rva,
                GET_ENTITY_COMPONENT_FN.entry,
            ),
            (
                "GET_ENTITY_COMPONENT_ANCHOR",
                GET_ENTITY_COMPONENT_ANCHOR_RVA,
                &GET_ENTITY_COMPONENT_ANCHOR,
            ),
            (
                "EXT_ALLOC_ENTRY_NULL_SITE",
                EXT_ALLOC_ENTRY_NULL_SITE_RVA,
                &EXT_ALLOC_ENTRY_NULL_SITE_BYTES,
            ),
            (
                "SCR_THREAD_RESET_FRAMES_FN",
                SCR_THREAD_RESET_FRAMES_FN.rva,
                SCR_THREAD_RESET_FRAMES_FN.entry,
            ),
            (
                "SCR_THREAD_RESET_FRAMES_ANCHOR",
                SCR_THREAD_RESET_FRAMES_ANCHOR_RVA,
                &SCR_THREAD_RESET_FRAMES_ANCHOR,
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
