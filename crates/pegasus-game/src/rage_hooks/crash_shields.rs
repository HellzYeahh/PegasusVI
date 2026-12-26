//! Byte-verified RAGE engine crash-prevention shield specifications for
//! `game_scarlett_master.exe` (Xbox Series 1.0.2.1).
//!
//! Covers four distinct retail crash classes discovered via static disassembly
//! and live stress analysis:
//! 1. **Visible Object List Bounds Guard (`+0x025E_6310`):** Prevents dense city
//!    or Ultra-LOD scenes from overflowing the fixed `47,500`-record buffer
//!    (`0x0940_BFF0..0x0957_F170`) and corrupting the adjacent atomic cursor
//!    (`0x0957_F170`), while also checking the `5,500`-batch limit (`0x0940_BFE0`).
//! 2. **48-Byte Draw-Record Pool Expansion & Exhaustion Guard (`+0x00CC_8170` /
//!    `+0x04F3_FAD0` / `+0x04F3_FC13`):** Guards pool-size expansion against 16-bit
//!    byte-capacity wrap (`0xFFE0`) and `0x5FFFFF` ceiling overflow, and shields
//!    `+0x04F3_FAD0` from falling through to the `vmovups [0 + 0x10], ymm0` null
//!    dereference at `+0x04F3_FC13` on transient exhaustion.
//! 3. **Frame-Context (`+0x008F_65B0` / `+0x008F_67E7`) & Startup Frame-Pool
//!    (`+0x0003_1E30` / `+0x0003_1F50`, `+0x0003_202C`) `int3` Yield Guards:**
//!    Yields cleanly until slots or frame heaps reset instead of trapping on
//!    deliberate `int3` instructions during transient stalls or startup races.
//! 4. **Script VM Null-Object (`+0x03DE_5CEA`, `+0x053F_3510`) & Handle-Cleanup
//!    (`+0x03DE_5028` / `+0x03DE_5030`) Guards:** Intercepts null entity/handle
//!    dereferences on despawned script objects cleanly without crashing the VM.

use super::{ByteSlice, DetourTarget, ImgRva};

/// Visible object list bounds guard (`+0x025E_6310`).
#[derive(Debug, Clone, Copy)]
pub struct VisibleObjectListGuardSpec {
    /// Atomic visible-record push function (`0x1425E6310`, `void(entity)`).
    pub push_record: DetourTarget,
    /// `lock xadd qword ptr [0x14957F170], rax` verification anchor (`0x1425E6326`).
    pub xadd_verify_rva: ImgRva,
    pub xadd_verify_bytes: ByteSlice,
    /// Base of the 47,500-entry × 32-byte visible object record array (`0x14940BFF0`).
    pub records_base_rva: ImgRva,
    /// Atomic record write cursor immediately following the array (`0x14957F170`).
    pub records_cursor_rva: ImgRva,
    /// Retail record capacity (`47_500 = 0xB98C`).
    pub records_cap: usize,
    /// Byte stride of one visible object record (`32`).
    pub record_stride: usize,
    /// Atomic batch counter immediately following the 5,500-entry batch array (`0x14940BFE0`).
    pub batches_count_rva: ImgRva,
    /// Retail batch capacity (`5_500 = 0x157C`).
    pub batches_cap: u32,
}

/// 48-byte draw-record pool expansion, 16-bit wrap guard, and exhaustion shield
/// (`+0x00CC_8170` / `+0x04F3_FAD0` / `+0x04F3_FC13`).
#[derive(Debug, Clone, Copy)]
pub struct DrawRecordPoolShieldSpec {
    /// Graphics heap / pool size setup (`0x140CC8170(cfg, rdx, r8d)`).
    pub cfg_init: DetourTarget,
    /// `mov eax, [rax+0x18]; shl eax, 4; lea ebx, [rax+2*rax]; mov [0x1477AE300], ebx`
    /// verification anchor (`0x140CC83EC`).
    pub cfg_size_verify_rva: ImgRva,
    pub cfg_size_verify_bytes: ByteSlice,
    /// `cmp edi, 0x5FFFFF` max byte-size check inside pool constructor (`0x140CC133D`).
    pub pool_max_verify_rva: ImgRva,
    pub pool_max_verify_bytes: ByteSlice,
    /// Global graphics heap capacity limit (`0x1477AEB18`, `u64`).
    pub gfx_heap_limit_rva: ImgRva,
    /// Lock-free 48-byte draw-record allocator (`0x144F3FAD0(out_idx: *mut u32) -> *mut u8`).
    pub alloc_record: DetourTarget,
    /// `vmovups ymmword ptr [rdi + 0x10], ymm0` null-deref crash anchor (`0x144F3FC13`).
    pub crash_store_verify_rva: ImgRva,
    pub crash_store_verify_bytes: ByteSlice,
    /// Global pointer to the 48-byte lock-free pool header (`0x148F237C8`).
    pub pool_ptr_rva: ImgRva,
    /// Global default 48-byte record template copied into freshly popped slots (`0x148FC0180`).
    pub default_template_rva: ImgRva,
    /// Byte stride of one draw record (`48 = 0x30`).
    pub record_stride: usize,
}

/// Frame-context (`+0x008F_67E7`) and startup frame-pool (`+0x0003_1F50`, `+0x0003_202C`)
/// `int3` yield/wait guard specifications.
#[derive(Debug, Clone, Copy)]
pub struct FrameYieldGuardSpec {
    /// Frame-context allocator (`0x1408F65B0`, 5 Win64 args).
    pub frame_ctx_alloc: DetourTarget,
    /// `cmp eax, 0x1FFFE; je 0x1408F67E7` verification anchor (`0x1408F6612`).
    pub frame_ctx_cmp_verify_rva: ImgRva,
    pub frame_ctx_cmp_verify_bytes: ByteSlice,
    /// Deliberate `int3` trap site (`0x1408F67E7`, expected `0xCC`).
    pub frame_ctx_int3_rva: ImgRva,
    /// Global frame-context pool pointer (`0x1499AAD38`).
    pub frame_ctx_pool_rva: ImgRva,
    /// Startup / per-frame linear frame-pool allocator (`0x140031E30`, 5 Win64 args).
    pub frame_pool_alloc: DetourTarget,
    /// Top-down overflow `int3` trap site (`0x140031F50`, expected `0xCC`).
    pub frame_pool_int3_top_rva: ImgRva,
    /// Bottom-up overflow `int3` trap site (`0x14003202C`, expected `0xCC`).
    pub frame_pool_int3_bottom_rva: ImgRva,
    /// Packed `(used_lo32, cap_hi32)` array for the 6 frame heaps (`0x1477AE340`).
    pub frame_heaps_state_rva: ImgRva,
    /// Number of tracked frame heaps (`6`).
    pub frame_heap_count: usize,
}

/// Script VM null-object (`+0x03DE_5CEA`, `+0x053F_3510`) and handle-cleanup
/// (`+0x03DE_5028` / `+0x03DE_5030`) guard specifications.
#[derive(Debug, Clone, Copy)]
pub struct ScriptVmGuardSpec {
    /// Script VM `mov rdi, [r15]; mov rcx, rdi` site (`0x143DE5CEA`, 6 bytes).
    pub null_obj_site_rva: ImgRva,
    pub null_obj_site_bytes: ByteSlice,
    /// Script object lookup callee (`0x1453F3510`) immediately called after `+0x03DE_5CEA`.
    pub null_obj_lookup: DetourTarget,
    /// Script VM handle/stack deref opcode (`0x143DE5028`, 10 bytes covering `mov edx, [rdx]`
    /// at `+0x03DE_5030`).
    pub handle_deref_site_rva: ImgRva,
    pub handle_deref_site_bytes: ByteSlice,
}

/// Aggregate of all 4 byte-verified RAGE engine crash-prevention shields.
#[derive(Debug, Clone, Copy)]
pub struct CrashShieldsSpec {
    pub visible_objects: VisibleObjectListGuardSpec,
    pub draw_record_pool: DrawRecordPoolShieldSpec,
    pub frame_yield: FrameYieldGuardSpec,
    pub script_vm: ScriptVmGuardSpec,
}
