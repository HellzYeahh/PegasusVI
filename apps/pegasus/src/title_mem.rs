//! Shared PegasusVI primitives for inspecting, calling, and patching a mapped
//! Xbox Series title image (`game_scarlett_master.exe`).
//!
//! Centralizes raw memory accessors, 16-byte aligned ABI scratch buffers,
//! trampoline function slots, transactional prologue/call-site verification,
//! TEB static TLS resolution, and unpoisoned lock wrappers so every hook
//! subsystem builds on one verifiable foundation.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use pegasus_game::hooks::{CallSite, Function};

/// Base address wrapper for a mapped title PE image.
#[derive(Clone, Copy, Debug)]
pub struct TitleImage {
    base: usize,
}

impl TitleImage {
    #[inline]
    pub const fn new(base: usize) -> Self {
        Self { base }
    }

    #[inline]
    pub const fn base(self) -> usize {
        self.base
    }

    /// Resolves an RVA inside the mapped image to a live virtual address.
    #[inline]
    pub const fn rva(self, offset: usize) -> usize {
        self.base + offset
    }

    /// Reads an unaligned value of type `T` from an absolute address in title memory.
    ///
    /// # Safety
    /// `addr` must point to readable memory of at least `size_of::<T>()` bytes.
    #[inline]
    pub unsafe fn read<T: Copy>(addr: usize) -> T {
        // SAFETY: Upheld by caller contract.
        unsafe { (addr as *const T).read_unaligned() }
    }

    /// Writes an unaligned value of type `T` to an absolute address in title memory.
    ///
    /// # Safety
    /// `addr` must point to writable memory of at least `size_of::<T>()` bytes.
    #[inline]
    pub unsafe fn write<T>(addr: usize, value: T) {
        // SAFETY: Upheld by caller contract.
        unsafe { (addr as *mut T).write_unaligned(value) }
    }

    /// Performs a volatile aligned load from a title global or shared slot.
    ///
    /// # Safety
    /// `addr` must be properly aligned and readable for `T`.
    #[inline]
    pub unsafe fn read_volatile<T: Copy>(addr: usize) -> T {
        // SAFETY: Upheld by caller contract.
        unsafe { (addr as *const T).read_volatile() }
    }

    /// Performs a volatile aligned store to a title global or shared slot.
    ///
    /// # Safety
    /// `addr` must be properly aligned and writable for `T`.
    #[inline]
    pub unsafe fn write_volatile<T>(addr: usize, value: T) {
        // SAFETY: Upheld by caller contract.
        unsafe { (addr as *mut T).write_volatile(value) }
    }

    /// Reads a title global at `rva` using an unaligned load.
    ///
    /// # Safety
    /// `self.rva(rva)` must point to a live title global of type `T`.
    #[inline]
    pub unsafe fn global_unaligned<T: Copy>(self, rva: usize) -> T {
        // SAFETY: Upheld by caller contract.
        unsafe { Self::read(self.rva(rva)) }
    }

    /// Reads a title global at `rva` using a volatile aligned load.
    ///
    /// # Safety
    /// `self.rva(rva)` must be aligned and readable for `T`.
    #[inline]
    pub unsafe fn global_volatile<T: Copy>(self, rva: usize) -> T {
        // SAFETY: Upheld by caller contract.
        unsafe { Self::read_volatile(self.rva(rva)) }
    }

    /// Returns a byte slice viewing `len` bytes starting at `self.rva(rva)`.
    ///
    /// # Safety
    /// `self.rva(rva)..self.rva(rva) + len` must lie within mapped readable memory.
    #[inline]
    pub unsafe fn code_slice<'a>(self, rva: usize, len: usize) -> &'a [u8] {
        // SAFETY: Upheld by caller contract.
        unsafe { std::slice::from_raw_parts(self.rva(rva) as *const u8, len) }
    }

    /// Transmutes the address at `rva` into a callable function pointer `F`.
    ///
    /// # Safety
    /// `self.rva(rva)` must be a live function entry matching the ABI of `F`.
    #[inline]
    pub unsafe fn fn_at<F: Copy>(self, rva: usize) -> F {
        let ptr = self.rva(rva);
        // SAFETY: Caller guarantees `F` is a function pointer matching `ptr`.
        unsafe { std::mem::transmute_copy(&ptr) }
    }

    /// Loads a virtual method pointer at byte offset `vt_offset` from `object`'s vtable.
    ///
    /// # Safety
    /// `object` must point to a live C++ object whose vtable has a valid entry at `vt_offset`
    /// matching ABI `F`.
    #[inline]
    pub unsafe fn vtable_fn<F: Copy>(object: usize, vt_offset: usize) -> F {
        // SAFETY: Caller guarantees valid vtable pointer and slot ABI.
        unsafe {
            let vtable = Self::read::<usize>(object);
            let entry = Self::read::<usize>(vtable + vt_offset);
            std::mem::transmute_copy(&entry)
        }
    }

    /// Installs a prologue-verified detour for `func`, storing the trampoline in `slot`.
    ///
    /// # Safety
    /// Image must be mapped and idle before title threads run; `hook_addr` must match `func`'s ABI.
    #[inline]
    pub unsafe fn install_detour(
        self,
        func: &Function,
        hook_addr: usize,
        slot: &TrampolineSlot,
    ) -> anyhow::Result<()> {
        // SAFETY: Upheld by caller contract.
        let (at, saved) = (self.rva(func.rva), slot.atomic());
        unsafe { pegasus_loader::detour(at, func.entry, func.rip_fixups, hook_addr, saved) }
            .map_err(anyhow::Error::from)
    }

    /// Replaces `func` whole with `hook_addr` after verifying its prologue bytes.
    ///
    /// # Safety
    /// Image must be mapped and idle before title threads run; `hook_addr` must match `func`'s ABI.
    #[inline]
    pub unsafe fn install_replace(self, func: &Function, hook_addr: usize) -> anyhow::Result<()> {
        // SAFETY: Upheld by caller contract.
        unsafe { pegasus_loader::replace(self.rva(func.rva), func.entry, hook_addr) }
            .map_err(anyhow::Error::from)
    }

    /// Replaces `expected` bytes at `rva` with equal-length `replacement` bytes.
    ///
    /// # Safety
    /// Image must be mapped and idle before title threads run.
    #[inline]
    pub unsafe fn install_patch(
        self,
        rva: usize,
        expected: &[u8],
        replacement: &[u8],
    ) -> anyhow::Result<()> {
        // SAFETY: Upheld by caller contract.
        unsafe { pegasus_loader::patch(self.rva(rva), expected, replacement) }
            .map_err(anyhow::Error::from)
    }

    /// Retargets a verified 5-byte direct call instruction to `target_addr`.
    ///
    /// # Safety
    /// Image must be mapped and idle before title threads run; `target_addr` must match callee ABI.
    #[inline]
    pub unsafe fn install_call_site(
        self,
        site: &CallSite,
        target_addr: usize,
    ) -> anyhow::Result<()> {
        // SAFETY: Upheld by caller contract.
        unsafe { pegasus_loader::call_site(self.rva(site.rva), &site.bytes, target_addr) }
            .map_err(anyhow::Error::from)
    }

    /// Invokes a 0-argument `extern "system"` title function at `rva`.
    ///
    /// # Safety
    /// `rva` must match `extern "system" fn() -> u64`.
    #[inline]
    pub unsafe fn call0(self, rva: usize) -> u64 {
        let callee: extern "system" fn() -> u64 = unsafe { self.fn_at(rva) };
        callee()
    }

    /// Invokes a 1-argument `extern "system"` title function at `rva`.
    ///
    /// # Safety
    /// `rva` must match `extern "system" fn(u64) -> u64`.
    #[inline]
    pub unsafe fn call1(self, rva: usize, arg0: u64) -> u64 {
        let callee: extern "system" fn(u64) -> u64 = unsafe { self.fn_at(rva) };
        callee(arg0)
    }

    /// Invokes a 2-argument `extern "system"` title function at `rva`.
    ///
    /// # Safety
    /// `rva` must match `extern "system" fn(u64, u64) -> u64`.
    #[inline]
    pub unsafe fn call2(self, rva: usize, arg0: u64, arg1: u64) -> u64 {
        let callee: extern "system" fn(u64, u64) -> u64 = unsafe { self.fn_at(rva) };
        callee(arg0, arg1)
    }

    /// Invokes a 3-argument `extern "system"` title function at `rva`.
    ///
    /// # Safety
    /// `rva` must match `extern "system" fn(u64, u64, u64) -> u64`.
    #[inline]
    pub unsafe fn call3(self, rva: usize, arg0: u64, arg1: u64, arg2: u64) -> u64 {
        let callee: extern "system" fn(u64, u64, u64) -> u64 = unsafe { self.fn_at(rva) };
        callee(arg0, arg1, arg2)
    }

    /// Invokes a 4-argument `extern "system"` title function at `rva`.
    ///
    /// # Safety
    /// `rva` must match `extern "system" fn(u64, u64, u64, u64) -> u64`.
    #[inline]
    pub unsafe fn call4(self, rva: usize, arg0: u64, arg1: u64, arg2: u64, arg3: u64) -> u64 {
        let callee: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { self.fn_at(rva) };
        callee(arg0, arg1, arg2, arg3)
    }
}

/// 16-byte aligned zero-initialized stack scratch buffer for passing Win64 ABI
/// descriptor and parameter structs into title functions.
#[repr(C, align(16))]
pub struct AlignedBuf<const N: usize> {
    bytes: [u8; N],
}

impl<const N: usize> AlignedBuf<N> {
    #[inline]
    pub const fn zeroed() -> Self {
        Self { bytes: [0u8; N] }
    }

    #[inline]
    pub fn addr(&self) -> usize {
        self.bytes.as_ptr() as usize
    }

    #[inline]
    pub fn mut_addr(&mut self) -> usize {
        self.bytes.as_mut_ptr() as usize
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    #[inline]
    pub fn bytes_mut(&mut self) -> &mut [u8; N] {
        &mut self.bytes
    }

    #[inline]
    pub fn set_u8(&mut self, offset: usize, value: u8) {
        self.bytes[offset] = value;
    }

    #[inline]
    pub fn set_u16(&mut self, offset: usize, value: u16) {
        self.bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    #[inline]
    pub fn set_u32(&mut self, offset: usize, value: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[inline]
    pub fn set_u64(&mut self, offset: usize, value: u64) {
        self.bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[inline]
    pub fn set_f32(&mut self, offset: usize, value: f32) {
        self.set_u32(offset, value.to_bits());
    }

    #[inline]
    pub fn get_u16(&self, offset: usize) -> u16 {
        u16::from_le_bytes([self.bytes[offset], self.bytes[offset + 1]])
    }

    #[inline]
    pub fn get_u32(&self, offset: usize) -> u32 {
        u32::from_le_bytes([
            self.bytes[offset],
            self.bytes[offset + 1],
            self.bytes[offset + 2],
            self.bytes[offset + 3],
        ])
    }

    #[inline]
    pub fn get_u64(&self, offset: usize) -> u64 {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&self.bytes[offset..offset + 8]);
        u64::from_le_bytes(raw)
    }

    /// Copies `LEN` raw bytes from an address in title memory into `self` at `offset`.
    ///
    /// # Safety
    /// `src_addr` must be readable for `LEN` bytes.
    #[inline]
    pub unsafe fn copy_from_title<const LEN: usize>(&mut self, offset: usize, src_addr: usize) {
        // SAFETY: Upheld by caller contract.
        let chunk: [u8; LEN] = unsafe { TitleImage::read(src_addr) };
        self.bytes[offset..offset + LEN].copy_from_slice(&chunk);
    }
}

/// Atomic holder for a detoured original-function trampoline pointer.
pub struct TrampolineSlot {
    addr: AtomicUsize,
}

impl TrampolineSlot {
    pub const fn empty() -> Self {
        Self {
            addr: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn atomic(&self) -> &AtomicUsize {
        &self.addr
    }

    #[inline]
    pub fn raw(&self) -> usize {
        self.addr.load(Ordering::Acquire)
    }

    /// Loads the stored trampoline address as a typed function pointer `F`.
    ///
    /// # Safety
    /// The detour must have been installed with a matching function signature `F`.
    #[inline]
    pub unsafe fn load_fn<F: Copy>(&self) -> F {
        let target = self.addr.load(Ordering::Acquire);
        // SAFETY: Caller guarantees `target` is a valid trampoline matching `F`.
        unsafe { std::mem::transmute_copy(&target) }
    }
}

/// Resolves the target address of a 5-byte x86-64 relative `call rel32` instruction
/// located at `site_addr` with raw bytes `[0xE8, b0, b1, b2, b3]`.
#[inline]
pub fn rel32_call_target(site_addr: usize, instruction: &[u8; 5]) -> usize {
    let disp = i32::from_le_bytes([
        instruction[1],
        instruction[2],
        instruction[3],
        instruction[4],
    ]);
    site_addr.wrapping_add(5).wrapping_add_signed(disp as isize)
}

/// Verifies that every `(label, Function)` entry matches the live mapped image bytes.
///
/// # Safety
/// `image` must be mapped and readable at every referenced RVA.
pub unsafe fn verify_function_prologues<'a>(
    image: TitleImage,
    entries: &[(&'a str, &'a Function, usize)],
) -> Result<(), (&'a str, usize)> {
    for &(label, func, _) in entries {
        // SAFETY: Upheld by caller contract.
        let actual = unsafe { image.code_slice(func.rva, func.entry.len()) };
        if actual != func.entry {
            return Err((label, func.rva));
        }
    }
    Ok(())
}

/// Verifies that a 5-byte direct call site matches its expected bytes in the image.
///
/// # Safety
/// `image` must be mapped and readable at `site.rva`.
pub unsafe fn verify_call_site(image: TitleImage, site: &CallSite) -> bool {
    // SAFETY: Upheld by caller contract.
    unsafe { image.code_slice(site.rva, site.bytes.len()) == site.bytes }
}

/// Resolves the calling thread's static TLS block belonging to the mapped title module.
///
/// The loader maps the title as a library with its own process TLS index rather than
/// slot 0; reading `gs:[0x58]` and indexing by `pegasus_loader::title_tls_index()`
/// matches the rewritten TLS accesses inside the title image.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline]
pub fn title_tls_block() -> usize {
    let tls_array: usize;
    // SAFETY: Windows x64 TEB stores `ThreadLocalStoragePointer` at `gs:[0x58]`.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, readonly, preserves_flags),
        );
    }
    let slot = pegasus_loader::title_tls_index().unwrap_or(0) as usize;
    // SAFETY: `tls_array` holds one pointer slot per registered process TLS index.
    unsafe { TitleImage::read::<usize>(tls_array + slot * size_of::<usize>()) }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
#[inline]
pub fn title_tls_block() -> usize {
    0
}

/// Locks a `Mutex`, recovering cleanly from poisoning.
#[inline]
pub fn unpoison_mutex<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Acquires a shared `RwLock` guard, recovering cleanly from poisoning.
#[inline]
pub fn unpoison_read<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rw.read().unwrap_or_else(PoisonError::into_inner)
}

/// Acquires an exclusive `RwLock` guard, recovering cleanly from poisoning.
#[inline]
pub fn unpoison_write<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rw.write().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_is_16_byte_aligned_and_roundtrips_le_fields() {
        let mut buf = AlignedBuf::<64>::zeroed();
        assert_eq!(buf.addr() % 16, 0);
        buf.set_u16(2, 0xABCD);
        buf.set_u32(8, 0x1234_5678);
        buf.set_u64(16, 0x0102_0304_0506_0708);
        buf.set_f32(32, 3.25);

        assert_eq!(buf.get_u16(2), 0xABCD);
        assert_eq!(buf.get_u32(8), 0x1234_5678);
        assert_eq!(buf.get_u64(16), 0x0102_0304_0506_0708);
        assert_eq!(f32::from_bits(buf.get_u32(32)), 3.25);
    }

    #[test]
    fn aligned_buf_copies_from_memory() {
        let source = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut buf = AlignedBuf::<32>::zeroed();
        // SAFETY: `source` is 16 readable bytes.
        unsafe { buf.copy_from_title::<16>(4, source.as_ptr() as usize) };
        assert_eq!(&buf.bytes_mut()[4..20], &source);
    }

    #[test]
    fn rel32_call_target_handles_positive_and_negative_displacements() {
        let forward = [0xE8, 0x10, 0x00, 0x00, 0x00];
        assert_eq!(rel32_call_target(0x1400_1000, &forward), 0x1400_1015);

        let backward_disp = (-0x20i32).to_le_bytes();
        let backward = [
            0xE8,
            backward_disp[0],
            backward_disp[1],
            backward_disp[2],
            backward_disp[3],
        ];
        assert_eq!(rel32_call_target(0x1400_1000, &backward), 0x1400_0FE5);
    }

    #[test]
    fn title_image_read_write_and_slice_work_on_backing_buffer() {
        let mut backing = [0u8; 64];
        let img = TitleImage::new(backing.as_mut_ptr() as usize);
        // SAFETY: `backing` is live and 64 bytes wide.
        unsafe {
            TitleImage::write::<u32>(img.rva(12), 0xCAFE_BABE);
            assert_eq!(TitleImage::read::<u32>(img.rva(12)), 0xCAFE_BABE);
            assert_eq!(img.global_unaligned::<u32>(12), 0xCAFE_BABE);
            assert_eq!(img.code_slice(12, 4), &0xCAFE_BABEu32.to_le_bytes());
        }
    }
}
