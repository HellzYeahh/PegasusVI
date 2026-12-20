//! Runtime x86-64 diagnostic trampolines for unresolved title imports.
//!
//! When an import table entry cannot be satisfied by HLE, host DLLs, or
//! companion title modules, the loader binds its IAT slot to an executable
//! 32-byte stub allocated from [`ImportStubArena`]. Each stub loads a pointer
//! to its leaked [`MissingExportRecord`] into `RCX` and tail-jumps to
//! [`dispatch_missing_import`], preserving the caller's stack frame and
//! return address under the Windows x64 ABI.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic as atom;

use anyhow::{Result, bail};
use windows_sys::Win32::System::{
    Diagnostics::Debug as win_dbg, Memory as win_mem, Threading as win_thr,
};

const PAGE_BYTES: usize = 4096;
const STUB_SLOT_BYTES: usize = 32;
const INT3_FILL: u8 = 0xCC;

/// Behavior executed when title code calls through an unresolved import stub.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UnimplementedPolicy {
    /// Log a warning the first time the symbol is called and return `0`.
    ReturnZero,
    /// Record the missing symbol, trigger a debugger break if attached, and abort.
    #[default]
    Trap,
}

/// Persistent metadata describing one unresolved import entry.
#[derive(Debug)]
pub(crate) struct MissingExportRecord {
    module_name: String,
    export_name: String,
    behavior: UnimplementedPolicy,
    invocations: atom::AtomicU64,
}

impl MissingExportRecord {
    pub(crate) fn leak_new(
        module_name: String,
        export_name: String,
        behavior: UnimplementedPolicy,
    ) -> &'static Self {
        Box::leak(Box::new(Self {
            module_name,
            export_name,
            behavior,
            invocations: atom::AtomicU64::new(0),
        }))
    }

    pub(crate) fn module_name(&self) -> &str {
        &self.module_name
    }

    pub(crate) fn export_name(&self) -> &str {
        &self.export_name
    }
}

/// Tail-jump target shared by every generated unresolved-import trampoline.
extern "system" fn dispatch_missing_import(record: &'static MissingExportRecord) -> u64 {
    let seen = record.invocations.fetch_add(1, atom::Ordering::Relaxed);
    match record.behavior {
        UnimplementedPolicy::ReturnZero => {
            if seen == 0 {
                tracing::warn!(
                    module = %record.module_name,
                    export = %record.export_name,
                    "unresolved title import invoked; returning 0"
                );
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(
                module = %record.module_name,
                export = %record.export_name,
                "unresolved title import invoked under trap policy"
            );
            let msg = format!(
                "pegasus: unimplemented import {}!{} called",
                record.module_name, record.export_name
            );
            crate::log_crash(&msg);
            // SAFETY: Win32 debugger queries/breaks require no pointer preconditions.
            unsafe {
                if win_dbg::IsDebuggerPresent() != 0 {
                    win_dbg::DebugBreak();
                }
            }
            std::process::abort();
        }
    }
}

/// Encodes one 32-byte x86-64 trampoline:
/// `mov rcx, record_va; mov rax, handler_va; jmp rax` followed by `int3` padding.
fn encode_trampoline(record_va: u64, handler_va: u64) -> [u8; STUB_SLOT_BYTES] {
    let mut slot = [INT3_FILL; STUB_SLOT_BYTES];
    // REX.W MOV RCX, imm64
    slot[0] = 0x48;
    slot[1] = 0xB9;
    slot[2..10].copy_from_slice(&record_va.to_le_bytes());
    // REX.W MOV RAX, imm64
    slot[10] = 0x48;
    slot[11] = 0xB8;
    slot[12..20].copy_from_slice(&handler_va.to_le_bytes());
    // JMP RAX (tail call preserves caller return address and stack alignment)
    slot[20] = 0xFF;
    slot[21] = 0xE0;
    slot
}

/// Page-aligned writable slab converted into read-execute memory once populated.
///
/// If dropped before [`Self::finalize_executable`] completes, the backing pages
/// are released via `VirtualFree`; once finalized, the pages remain live for
/// the remainder of the process because IAT slots point into them.
pub(crate) struct ImportStubArena {
    region: Option<NonNull<u8>>,
    byte_capacity: usize,
    write_cursor: usize,
}

impl ImportStubArena {
    /// Reserves and commits read-write pages large enough for `stub_count` entries.
    pub(crate) fn allocate(stub_count: usize) -> Result<Self> {
        let min_bytes = stub_count
            .max(1)
            .checked_mul(STUB_SLOT_BYTES)
            .ok_or_else(|| anyhow::anyhow!("import stub slab size overflow"))?;
        let byte_capacity = min_bytes.next_multiple_of(PAGE_BYTES);
        // SAFETY: anonymous private memory reservation with no address hint.
        let ptr = unsafe {
            win_mem::VirtualAlloc(
                std::ptr::null(),
                byte_capacity,
                win_mem::MEM_RESERVE | win_mem::MEM_COMMIT,
                win_mem::PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        let Some(region) = NonNull::new(ptr) else {
            bail!(
                "VirtualAlloc({byte_capacity} bytes) for import trampolines failed: {}",
                std::io::Error::last_os_error()
            );
        };
        Ok(Self {
            region: Some(region),
            byte_capacity,
            write_cursor: 0,
        })
    }

    /// Appends one trampoline targeting `record` and returns its callable VA.
    pub(crate) fn append_stub(&mut self, record: &'static MissingExportRecord) -> Result<usize> {
        let next_cursor = self
            .write_cursor
            .checked_add(STUB_SLOT_BYTES)
            .ok_or_else(|| anyhow::anyhow!("import stub cursor overflow"))?;
        if next_cursor > self.byte_capacity {
            bail!(
                "import stub slab exhausted ({} / {} bytes)",
                self.write_cursor,
                self.byte_capacity
            );
        }
        let region = self
            .region
            .ok_or_else(|| anyhow::anyhow!("import stub slab already finalized"))?;
        let handler_fn: extern "system" fn(&'static MissingExportRecord) -> u64 =
            dispatch_missing_import;
        let machine_code = encode_trampoline(
            std::ptr::from_ref(record) as usize as u64,
            handler_fn as *const () as usize as u64,
        );
        // SAFETY: `write_cursor + STUB_SLOT_BYTES <= byte_capacity` and pages are PAGE_READWRITE.
        let entry_ptr = unsafe {
            let dest = region.as_ptr().add(self.write_cursor);
            std::ptr::copy_nonoverlapping(machine_code.as_ptr(), dest, STUB_SLOT_BYTES);
            dest
        };
        self.write_cursor = next_cursor;
        Ok(entry_ptr as usize)
    }

    /// Switches the slab to `PAGE_EXECUTE_READ`, flushes the instruction cache,
    /// and leaks the allocation permanently so bound IAT slots stay valid.
    pub(crate) fn finalize_executable(mut self) -> Result<()> {
        let Some(region) = self.region else {
            return Ok(());
        };
        let mut prior_prot = 0u32;
        // SAFETY: region covers the exact range allocated in `allocate`.
        let changed = unsafe {
            win_mem::VirtualProtect(
                region.as_ptr().cast::<c_void>(),
                self.byte_capacity,
                win_mem::PAGE_EXECUTE_READ,
                &mut prior_prot,
            )
        };
        if changed == 0 {
            bail!(
                "VirtualProtect(RX) for import trampolines failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: flushes instruction cache for freshly generated code in our process.
        unsafe {
            win_dbg::FlushInstructionCache(
                win_thr::GetCurrentProcess(),
                region.as_ptr().cast::<c_void>(),
                self.byte_capacity,
            );
        }
        // Leak intentionally after sealing: bound IAT entries hold pointers into this slab.
        self.region = None;
        Ok(())
    }
}

impl Drop for ImportStubArena {
    fn drop(&mut self) {
        let Some(region) = self.region.take() else {
            return;
        };
        let addr = region.as_ptr().cast::<c_void>();
        // SAFETY: releasing an unfinalized slab owned exclusively by `self`.
        let _ = unsafe { win_mem::VirtualFree(addr, 0, win_mem::MEM_RELEASE) };
    }
}

#[cfg(test)]
mod thunk_arena_tests {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

    use super::{
        INT3_FILL, ImportStubArena, MissingExportRecord, PAGE_BYTES, STUB_SLOT_BYTES,
        UnimplementedPolicy, atom, encode_trampoline,
    };

    #[test]
    fn trampoline_decodes_to_tail_jump_sequence() {
        let fake_record = 0x0000_1234_5678_9ABCu64;
        let fake_handler = 0x0000_7FF7_DEAD_BEEFu64;
        let bytes = encode_trampoline(fake_record, fake_handler);

        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000_0000, DecoderOptions::NONE);
        let insn0 = decoder.decode();
        assert_eq!(insn0.mnemonic(), Mnemonic::Mov);
        assert_eq!(insn0.op0_register(), Register::RCX);
        assert_eq!(insn0.immediate64(), fake_record);

        let insn1 = decoder.decode();
        assert_eq!(insn1.mnemonic(), Mnemonic::Mov);
        assert_eq!(insn1.op0_register(), Register::RAX);
        assert_eq!(insn1.immediate64(), fake_handler);

        let insn2 = decoder.decode();
        assert_eq!(insn2.mnemonic(), Mnemonic::Jmp);
        assert_eq!(insn2.op0_register(), Register::RAX);

        assert!(bytes[22..].iter().all(|&b| b == INT3_FILL));
    }

    #[test]
    fn arena_rejects_overflow_and_executes_return_zero_stub() {
        let mut arena = ImportStubArena::allocate(1).expect("allocate one page");
        let rec = MissingExportRecord::leak_new(
            "test_missing.dll".into(),
            "DummyApi".into(),
            UnimplementedPolicy::ReturnZero,
        );
        let stub_va = arena.append_stub(rec).expect("first stub fits");

        // Fill remaining 127 slots in the 4 KiB page, then confirm the 129th fails.
        for _ in 1..(PAGE_BYTES / STUB_SLOT_BYTES) {
            arena.append_stub(rec).expect("slot fits in 4 KiB page");
        }
        assert!(arena.append_stub(rec).is_err());

        arena.finalize_executable().expect("seal RX");
        // SAFETY: stub_va points to a sealed x64 ReturnZero trampoline returning u64.
        let stub_fn: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(stub_va) };
        assert_eq!(stub_fn(0xAA, 0xBB), 0);
        assert_eq!(stub_fn(0xCC, 0xDD), 0);
        assert_eq!(rec.invocations.load(atom::Ordering::Relaxed), 2);
    }
}
