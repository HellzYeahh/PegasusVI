//! Safe x64 script-thread hook on `PLAYER_PED_ID` (`0x6471_F11F_F69D_8A77`):
//! - Atomic 8-byte jump patch with thread suspension + icache flush.
//! - Elects the dominant per-frame game script thread so script-thread-keyed
//!   entity flags remain owned consistently across toggles.
//! - Provides TLS script-program inspection (`gs:[0x58]` -> `+0x1478` -> vtable[4])
//!   and strong-handle `pin`/`unpin` helpers for safe async entity/item creation.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualProtect,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread,
    SuspendThread, THREAD_SUSPEND_RESUME,
};

use super::natives::{self, EntityRef, NativeCaller};
use super::pe_scan::{self, EnginePatterns, NativeMap, TitleImageInfo};
use crate::host_bridge;

/// Expected 1.0.2.1 `PLAYER_PED_ID` handler opening:
/// `push rsi; push rdi; push rbx; sub rsp, 30h; cmp dword [rcx+10h], 0` (first 8 bytes).
const EXPECTED_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x83];

pub struct ScriptContext<'a> {
    pub info: &'a TitleImageInfo,
    pub natives: NativeCaller<'a>,
    pub patterns: EnginePatterns,
    #[allow(dead_code)]
    pub thread_id: i32,
    #[allow(dead_code)]
    pub frame: i32,
}

impl<'a> ScriptContext<'a> {
    /// Finds the calling thread's RAGE TLS block whose script context at `+0x1478`
    /// resolves a valid script program containing type-range tables.
    pub fn tls_script_block(&self) -> Option<usize> {
        let tls_array: u64;
        // SAFETY: Reading x64 Windows TEB ThreadLocalStoragePointer (`gs:[0x58]`).
        unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) tls_array) };
        if tls_array < 0x10000 {
            return None;
        }
        for slot in 0..128usize {
            let Some(blk) = pe_scan::read_u64(tls_array as usize + slot * 8).map(|v| v as usize)
            else {
                continue;
            };
            if blk < 0x10000 {
                continue;
            }
            let Some(ctx) = pe_scan::read_u64(blk + 0x1478).map(|v| v as usize) else {
                continue;
            };
            if ctx < 0x10000 {
                continue;
            }
            let Some(vt) = pe_scan::read_u64(ctx).map(|v| v as usize) else {
                continue;
            };
            if !self.info.contains_ptr(vt) {
                continue;
            }
            let Some(fn4) = pe_scan::read_u64(vt + 0x20).map(|v| v as usize) else {
                continue;
            };
            if !self.info.contains_ptr(fn4) {
                continue;
            }
            return Some(blk);
        }
        None
    }

    /// Resolves the current thread's script program object (`vtable[4](ctx)`).
    pub fn script_program(&self) -> Option<usize> {
        let blk = self.tls_script_block()?;
        let ctx = pe_scan::read_u64(blk + 0x1478)? as usize;
        let vt = pe_scan::read_u64(ctx)? as usize;
        let fn4 = pe_scan::read_u64(vt + 0x20)? as usize;
        if !self.info.contains_ptr(fn4) {
            return None;
        }
        // SAFETY: Validated title vtable accessor inside mapped game image.
        let get_prog: unsafe extern "win64" fn(usize) -> usize =
            unsafe { std::mem::transmute(fn4) };
        let prog = unsafe { get_prog(ctx) };
        if prog < 0x10000 {
            return None;
        }
        let count = pe_scan::read_u32(prog + 0x144)?;
        let tab = pe_scan::read_u64(prog + 0x148)? as usize;
        if count == 0 || !pe_scan::is_readable(tab, 24) {
            return None;
        }
        Some(prog)
    }

    /// Looks up the current script program's token for a task type hash (`+0x10` in 136-byte type records).
    pub fn task_token_for(&self, type_hash: u64) -> Option<u32> {
        let prog = self.script_program()?;
        let count = pe_scan::read_u32(prog + 0x144)?.min(64);
        let tab = pe_scan::read_u64(prog + 0x148)? as usize;
        for i in 0..count as usize {
            let entry_addr = tab + i * 24;
            let module = pe_scan::read_u64(entry_addr)? as usize;
            let base_tok = pe_scan::read_u32(entry_addr + 16)?;
            let end_tok = pe_scan::read_u32(entry_addr + 20)?;
            if module < 0x10000 || end_tok <= base_tok {
                continue;
            }
            let Some(recs) = pe_scan::read_u64(module + 0x30).map(|v| v as usize) else {
                continue;
            };
            let span = (end_tok - base_tok).min(65536) as usize;
            for k in 0..span {
                let h_addr = recs + k * 136 + 0x10;
                if let Some(h) = pe_scan::read_u64(h_addr) {
                    if h == type_hash {
                        return Some(base_tok + k as u32);
                    }
                } else {
                    break;
                }
            }
        }
        None
    }

    /// Pins a managed async task object via the title's strong-handle helper.
    pub fn pin_task(&self, task_obj: u64) -> Option<[u64; 4]> {
        if self.patterns.pin_fn == 0 || !pe_scan::is_readable(task_obj as usize, 0x40) {
            return None;
        }
        let mut holder = [0u64; 4];
        // SAFETY: Verified `pin` engine helper signature `void(void* holder, void* obj)`.
        let pin: unsafe extern "win64" fn(*mut u64, usize) =
            unsafe { std::mem::transmute(self.patterns.pin_fn) };
        unsafe { pin(holder.as_mut_ptr(), task_obj as usize) };
        if (holder[0] as u32) != 0 {
            Some(holder)
        } else {
            None
        }
    }

    /// Releases a previously pinned strong handle once its async task has completed.
    pub fn unpin_task(&self, holder: &mut [u64; 4]) {
        if self.patterns.unpin_fn == 0 || (holder[0] as u32) == 0 {
            return;
        }
        // SAFETY: Verified `unpin` engine helper signature `void(void* holder)`.
        let unpin: unsafe extern "win64" fn(*mut u64) =
            unsafe { std::mem::transmute(self.patterns.unpin_fn) };
        unsafe { unpin(holder.as_mut_ptr()) };
        holder[0] = 0;
    }

    /// Resolves a strong handle's current GC object pointer through `[tls + 0x1470]`.
    pub fn resolve_strong_handle(&self, handle: u32) -> Option<usize> {
        let blk = self.tls_script_block()?;
        let ctx = pe_scan::read_u64(blk + 0x1470)? as usize;
        let slots = pe_scan::read_u64(ctx + 0x1610)? as usize;
        let stride = pe_scan::read_u32(ctx + 0x161C)? as usize;
        if slots < 0x10000 || stride == 0 {
            return None;
        }
        let idx = ((handle >> 4) & 0x00FF_FFFF) as usize;
        let raw = pe_scan::read_u64(slots + idx * stride)?;
        let obj = (raw & 0x00FF_FFFF_FFFF_FFFF) as usize;
        (obj >= 0x10000).then_some(obj)
    }

    /// Polls a pinned async task: `Ok(Some(entity))` when finished cleanly,
    /// `Ok(None)` while still running, `Err(())` when task returned an error object.
    pub fn poll_pinned_task(&self, holder: &[u64; 4]) -> Result<Option<EntityRef>, ()> {
        let Some(obj) = self.resolve_strong_handle(holder[0] as u32) else {
            return Ok(None);
        };
        let mut q = [0u64; 8];
        let mut raw = [0u8; 64];
        if !pe_scan::read_bytes(obj, &mut raw) {
            return Ok(None);
        }
        for i in 0..8 {
            q[i] = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
        }
        let status = ((q[2] >> 16) & 0xFF) as u8;
        if status != 5 {
            return Ok(None);
        }
        if q[4] != 0 {
            return Err(());
        }
        Ok(Some(EntityRef { lo: q[5], hi: q[6] }))
    }
}

struct HookRuntime {
    info: TitleImageInfo,
    natives: NativeMap,
    patterns: EnginePatterns,
}

static RUNTIME: OnceLock<HookRuntime> = OnceLock::new();
static HOOK_ACTIVE: AtomicBool = AtomicBool::new(false);
static REENTRANT_GUARD: AtomicBool = AtomicBool::new(false);
static ELECTED_THREAD: AtomicI32 = AtomicI32::new(-1);
static TICK_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME: AtomicI32 = AtomicI32::new(-1);
static PATCH_SITE: AtomicUsize = AtomicUsize::new(0);

type TickCallback = fn(&ScriptContext<'_>);
static TICK_CB: OnceLock<TickCallback> = OnceLock::new();

#[derive(Default)]
struct ElectionState {
    chosen: i32,
    chosen_last_frame: i32,
    elect_start_frame: i32,
    candidates: Vec<(i32, i32, i32)>, // (thread_id, frame_hits, last_frame)
}

static ELECTION: Mutex<ElectionState> = Mutex::new(ElectionState {
    chosen: -1,
    chosen_last_frame: -1,
    elect_start_frame: -1,
    candidates: Vec::new(),
});

pub fn is_hook_active() -> bool {
    HOOK_ACTIVE.load(Ordering::Acquire)
}

pub fn elected_thread_id() -> i32 {
    ELECTED_THREAD.load(Ordering::Relaxed)
}

pub fn tick_count() -> u64 {
    TICK_COUNT.load(Ordering::Relaxed)
}

pub fn runtime_stats() -> (usize, usize, bool, bool) {
    if let Some(rt) = RUNTIME.get() {
        (
            rt.info.base,
            rt.natives.len(),
            rt.patterns.pin_fn != 0 && rt.patterns.unpin_fn != 0,
            rt.info.is_1021(),
        )
    } else {
        (0, 0, false, false)
    }
}

/// Suspends sibling threads briefly during the 8-byte atomic detour patch.
struct ThreadFreeze(Vec<u32>);

impl ThreadFreeze {
    fn acquire() -> Self {
        let mut suspended = Vec::new();
        let pid = unsafe { GetCurrentProcessId() };
        let me = unsafe { GetCurrentThreadId() };
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap == -1isize as _ || snap.is_null() {
            return Self(suspended);
        }
        let mut te = THREADENTRY32 {
            dwSize: std::mem::size_of::<THREADENTRY32>() as u32,
            ..Default::default()
        };
        if unsafe { Thread32First(snap, &mut te) } != 0 {
            loop {
                if te.th32OwnerProcessID == pid && te.th32ThreadID != me {
                    let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, te.th32ThreadID) };
                    if !h.is_null() {
                        if unsafe { SuspendThread(h) } != u32::MAX {
                            suspended.push(te.th32ThreadID);
                        }
                        unsafe { CloseHandle(h) };
                    }
                }
                if unsafe { Thread32Next(snap, &mut te) } == 0 {
                    break;
                }
            }
        }
        unsafe { CloseHandle(snap) };
        Self(suspended)
    }
}

impl Drop for ThreadFreeze {
    fn drop(&mut self) {
        for &tid in &self.0 {
            let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, tid) };
            if !h.is_null() {
                unsafe {
                    ResumeThread(h);
                    CloseHandle(h);
                }
            }
        }
    }
}

fn alloc_trampoline_near(target: usize) -> Option<usize> {
    let base_aligned = target & !0xFFFF;
    let try_at = |addr: usize| -> Option<usize> {
        // SAFETY: Attempting a near-target 4 KiB RWX page allocation for the detour trampoline.
        let p = unsafe {
            VirtualAlloc(
                addr as *const _,
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if p.is_null() {
            return None;
        }
        let delta = (p as isize).wrapping_sub(target as isize + 5);
        if (i32::MIN as isize..=i32::MAX as isize).contains(&delta) {
            Some(p as usize)
        } else {
            // SAFETY: Free allocation that fell outside relative 32-bit jump reach.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            None
        }
    };
    for step in 1..30_000usize {
        let offset = step * 0x10000;
        if let Some(below) = base_aligned.checked_sub(offset)
            && below >= 0x10000
            && let Some(p) = try_at(below)
        {
            return Some(p);
        }
        if let Some(above) = base_aligned.checked_add(offset)
            && let Some(p) = try_at(above)
        {
            return Some(p);
        }
    }
    None
}

fn build_trampoline(resume_addr: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(128);
    // Save volatile GPRs (rax, rcx, rdx, r8..r11) + align stack
    code.extend_from_slice(&[
        0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
    ]);
    // Save xmm0..xmm5 (96 bytes)
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x60]);
    for n in 0..6u8 {
        code.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x44 | (n << 3), 0x24, n * 0x10]);
    }
    // Shadow space (32 bytes) + call script_tick_entry
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]);
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(
        &(script_tick_entry as extern "win64" fn() as usize as u64).to_le_bytes(),
    );
    code.extend_from_slice(&[0xFF, 0xD0]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20]);
    // Restore xmm0..xmm5
    for n in 0..6u8 {
        code.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x44 | (n << 3), 0x24, n * 0x10]);
    }
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x60]);
    // Restore volatile GPRs
    code.extend_from_slice(&[
        0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58,
    ]);
    // Replay stolen 7-byte prologue (`push rsi; push rdi; push rbx; sub rsp, 30h`)
    code.extend_from_slice(&EXPECTED_PROLOGUE[..7]);
    // Absolute jump back into original handler (+7)
    code.extend_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&(resume_addr as u64).to_le_bytes());
    code
}

extern "win64" fn script_tick_entry() {
    if !HOOK_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if REENTRANT_GUARD
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(script_tick_inner));
    REENTRANT_GUARD.store(false, Ordering::Release);
}

fn script_tick_inner() {
    let Some(rt) = RUNTIME.get() else {
        return;
    };
    let caller = NativeCaller { map: &rt.natives };
    let frame = caller.frame_count();
    let tid = caller.thread_id();
    if tid <= 0 || frame <= 0 {
        return;
    }

    // Run once per frame on the elected persistent script thread (or during election).
    let should_run = {
        let Ok(mut el) = ELECTION.try_lock() else {
            return;
        };
        if el.chosen > 0 {
            if tid == el.chosen {
                el.chosen_last_frame = frame;
                true
            } else if frame.saturating_sub(el.chosen_last_frame) > 120 {
                // Elected script ended; re-elect quickly.
                el.chosen = -1;
                el.elect_start_frame = frame;
                el.candidates.clear();
                false
            } else {
                false
            }
        } else {
            if el.elect_start_frame < 0 {
                el.elect_start_frame = frame;
            }
            if let Some(entry) = el.candidates.iter_mut().find(|c| c.0 == tid) {
                if entry.2 != frame {
                    entry.1 += 1;
                    entry.2 = frame;
                }
            } else if el.candidates.len() < 128 {
                el.candidates.push((tid, 1, frame));
            }
            // Fast 30-frame (~0.5s) election so trainer features wake almost immediately.
            if frame.saturating_sub(el.elect_start_frame) >= 30 && !el.candidates.is_empty() {
                if let Some(&(best_tid, hits, _)) = el.candidates.iter().max_by_key(|c| c.1) {
                    el.chosen = best_tid;
                    el.chosen_last_frame = frame;
                    ELECTED_THREAD.store(best_tid, Ordering::Release);
                    host_bridge::log_line(&format!(
                        "script_hook: elected script thread {best_tid} ({hits} frames, {} candidates)",
                        el.candidates.len()
                    ));
                    best_tid == tid
                } else {
                    false
                }
            } else {
                false
            }
        }
    };

    if !should_run {
        return;
    }
    if LAST_FRAME.swap(frame, Ordering::AcqRel) == frame {
        return;
    }

    TICK_COUNT.fetch_add(1, Ordering::Relaxed);
    let ctx = ScriptContext {
        info: &rt.info,
        natives: caller,
        patterns: rt.patterns,
        thread_id: tid,
        frame,
    };
    if let Some(cb) = TICK_CB.get() {
        cb(&ctx);
    }
}

/// Scans `game_scarlett_master.exe` at `base` and installs the `PLAYER_PED_ID` script-thread hook.
pub fn install(base: usize, on_tick: TickCallback) -> Result<(usize, bool), String> {
    let info = TitleImageInfo::parse(base).ok_or("failed to parse title PE64 header")?;
    let natives = NativeMap::scan(&info);
    let native_count = natives.len();
    let patterns = pe_scan::resolve_engine_patterns(&info);
    let spawn_ready = patterns.pin_fn != 0 && patterns.unpin_fn != 0;

    let Some(target) = natives.get(natives::PLAYER_PED_ID) else {
        return Err(format!(
            "PLAYER_PED_ID native not found ({native_count} natives scanned)"
        ));
    };

    let mut actual = [0u8; 8];
    if !pe_scan::read_bytes(target, &mut actual) {
        return Err("PLAYER_PED_ID handler memory not readable".into());
    }
    if actual != EXPECTED_PROLOGUE {
        return Err(format!(
            "PLAYER_PED_ID prologue mismatch at {target:#x}: {:02x?}",
            actual
        ));
    }

    let tramp_addr =
        alloc_trampoline_near(target).ok_or("could not allocate near-reach trampoline page")?;
    let tramp_code = build_trampoline(target + 7);
    // SAFETY: Fresh RWX trampoline page allocated by `VirtualAlloc`.
    unsafe {
        std::ptr::copy_nonoverlapping(tramp_code.as_ptr(), tramp_addr as *mut u8, tramp_code.len());
        FlushInstructionCache(
            GetCurrentProcess(),
            tramp_addr as *const _,
            tramp_code.len(),
        );
    }

    let _ = TICK_CB.set(on_tick);
    let _ = RUNTIME.set(HookRuntime {
        info,
        natives,
        patterns,
    });

    // Build atomic 8-byte replacement: `jmp rel32` (5 bytes) + `nop; nop` (2 bytes) + preserved 8th byte `0x83`.
    let rel32 = ((tramp_addr as isize) - (target as isize + 5)) as i32;
    let mut patch = [0u8; 8];
    patch[0] = 0xE9;
    patch[1..5].copy_from_slice(&rel32.to_le_bytes());
    patch[5] = 0x90;
    patch[6] = 0x90;
    patch[7] = actual[7];
    let patch_qword = u64::from_le_bytes(patch);

    {
        let _freeze = ThreadFreeze::acquire();
        let mut old_prot = 0u32;
        // SAFETY: Patching 8 bytes of verified `PLAYER_PED_ID` prologue while sibling threads are paused.
        let ok =
            unsafe { VirtualProtect(target as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old_prot) };
        if ok == 0 {
            return Err("VirtualProtect failed on PLAYER_PED_ID".into());
        }
        unsafe {
            (*(target as *const AtomicU64)).store(patch_qword, Ordering::SeqCst);
            VirtualProtect(target as *const _, 8, old_prot, &mut old_prot);
            FlushInstructionCache(GetCurrentProcess(), target as *const _, 8);
        }
    }

    PATCH_SITE.store(target, Ordering::Release);
    HOOK_ACTIVE.store(true, Ordering::Release);
    host_bridge::log_line(&format!(
        "script_hook: hooked PLAYER_PED_ID at {target:#x} -> tramp {tramp_addr:#x} ({native_count} natives, spawn_ready={spawn_ready})"
    ));
    Ok((native_count, spawn_ready))
}
