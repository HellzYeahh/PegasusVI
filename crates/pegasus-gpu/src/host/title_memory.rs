//! Reading and writing the title's memory from the host side.
//!
//! The title can unmap its pages at any time (tiled memory, page mappings),
//! and some ranges it hands us run into guard pages at the bottom of thread
//! stacks. Touching such a page directly would fault or take the guard off,
//! so every access here goes through a path that reports a missing page
//! instead: the in-place reader of `crate::safecopy` where the source is
//! known readable, otherwise the kernel (`ReadProcessMemory`,
//! `NtWriteVirtualMemory`).
//!
//! Asking Windows first (`VirtualQuery`) walks the page tables to the end
//! of the region: about 2 ms a call in the title's big pools, which held
//! copies to 100-200 MB/s and was a seventh of the submitting thread's time
//! in gameplay (71 of 500 looks in one run). So the whole range is tried
//! first, and only a failure is looked into, a page at a time.

use std::sync::OnceLock;

use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The first fallback's piece: a 64 KiB allocation granule.
const GRANULE: usize = 64 << 10;
/// The second fallback's piece: one page.
const PAGE: usize = 4 << 10;

/// Splits `[start, start + len)` wherever it crosses a multiple of `step`,
/// first piece first.
pub(super) fn pieces(
    start: usize,
    len: usize,
    step: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let end = start + len;
    let mut next = start;
    std::iter::from_fn(move || {
        if next >= end {
            return None;
        }
        let here = next;
        next = (here - here % step + step).min(end);
        Some((here, next - here))
    })
}

/// Tries `attempt` on `[start, start + len)` a granule at a time, and on a
/// granule that fails a page at a time; `lost` gets each page that failed
/// too.
fn granule_then_page(
    start: usize,
    len: usize,
    mut attempt: impl FnMut(usize, usize) -> bool,
    mut lost: impl FnMut(usize, usize),
) {
    for (granule, granule_len) in pieces(start, len, GRANULE) {
        if attempt(granule, granule_len) {
            continue;
        }
        for (page, page_len) in pieces(granule, granule_len, PAGE) {
            if !attempt(page, page_len) {
                lost(page, page_len);
            }
        }
    }
}

/// Copies title memory at submission. The ranges were checked against
/// their resources when recorded, but the title may have unmapped pages of
/// them since: those read as zeros here. A title destination (`title_dst`)
/// that is not all mapped is left as it is.
#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _zone = pegasus_tracy::zone_fine!("copy of title memory");
    let (to, from) = (dst as usize, src as usize);
    // Pieces (`crate::pieces`) copy among themselves on the card
    // (`crate::list` `copy_owned`), so a title copy touching one is turned
    // away here.
    if title_dst {
        let bytes = len as u64;
        let touches_piece =
            crate::pieces::holds(to as u64, bytes) || crate::pieces::holds(from as u64, bytes);
        if touches_piece {
            crate::pieces::refused(crate::pieces::RefusedWrite::TitleCopy, to as u64, bytes);
            return;
        }
        // Into a live piece's system copy, which the piece does not see:
        // counted.
        #[cfg(feature = "diagnostics")]
        crate::pieces::ours(to, len, crate::pieces::OwnWrite::TitleCopy);
    }
    note_read_of_taken(src, len);
    if len == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::regions::read_any(from, len);
        if title_dst {
            crate::regions::into(to, len);
        }
    }
    // The kernel writes a title destination, so it must not be guarded
    // while it does; its watchers hear of the write when this is dropped,
    // at the end, whichever way the bytes went in. Buffer objects of
    // `crate::bufobj`'s class there leave it first.
    let _title_written = match title_dst {
        true => {
            crate::bufobj::layer_writes(to, len);
            Some(crate::watch::writing(to, len))
        }
        false => None,
    };
    // Into title memory always through the kernel: its protection is the
    // title's, or ours just given back, and `crate::safecopy` reads in
    // place only into memory of ours.
    let in_place = !title_dst;
    #[cfg(feature = "diagnostics")]
    let move_started = std::time::Instant::now();
    let all_there = read_to(src, dst, len, in_place);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::MoveUs,
        move_started.elapsed().as_micros() as u64,
    );
    if all_there {
        return;
    }
    // A source page is missing, or the destination is not all mapped. In
    // the latter case the destination stays as it is (the kernel may have
    // written its first pages).
    let destination_mapped = !title_dst || crate::texture::committed(dst, len);
    if !destination_mapped {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let fallback_started = std::time::Instant::now();
    let big_host_copy = in_place && len >= GRANULE;
    if big_host_copy {
        read_around_holes(src, dst, len);
    } else {
        read_by_pieces(src, dst, len, in_place);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::SparseUs,
        fallback_started.elapsed().as_micros() as u64,
    );
}

/// A read from a buffer the card owns (`crate::wcheap`), whose bytes in
/// title memory are not the card's: counted by reader.
#[track_caller]
fn note_read_of_taken(src: *const u8, bytes: usize) {
    let at = src as usize;
    if crate::regions::touches_taken(at, bytes) {
        let reader = std::panic::Location::caller();
        crate::regions::stale_read(at, bytes, reader);
    }
}

/// What Windows says of the region at `at`, or `None` if it says nothing.
fn region_at(at: *const u8) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain old data, filled by the query below.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let want = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the query only inspects the address and fills `info`.
    let got = unsafe { VirtualQuery(at.cast(), &mut info, want) };
    (got == want).then_some(info)
}

/// After a failed bulk read into host memory: walks the source region by
/// region, zeroing what is not there and reading what is. Nothing learned
/// is kept for the next copy, since the title may remap the same address.
fn read_around_holes(src: *const u8, dst: *mut u8, len: usize) {
    let _zone = pegasus_tracy::zone!("read around unmapped pages");
    let mut done = 0;
    while done < len {
        let from = src.wrapping_add(done);
        let into = dst.wrapping_add(done);
        let left = len - done;
        let info = region_at(from);
        let span = info.map_or(0, |info| {
            let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            region_end.saturating_sub(from as usize).min(left)
        });
        let Some(info) = info.filter(|_| span != 0) else {
            read_by_pieces(from, into, left, true);
            return;
        };
        let guarded = info.Protect & PAGE_GUARD != 0;
        #[cfg(feature = "diagnostics")]
        if guarded && info.State == MEM_COMMIT {
            note_guard_page(src, len, &info);
        }
        // A guard page (a thread's stack beside title memory) holds none of
        // the title's GPU data. Reading it takes the guard off or overflows
        // a stack: two runs found copies reaching ten such pages at the
        // bottom of thread stacks (a window at 0, windows in the low heaps).
        let absent = info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guarded;
        if absent {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, span as u64);
            // SAFETY: this path only runs for a writable host destination.
            unsafe { into.write_bytes(0, span) };
        } else if !read(from, into, span) {
            // The mapping changed between the question and the read.
            read_by_pieces(from, into, span, true);
        }
        done += span;
    }
}

/// Diagnostics: a copy of title memory reached a guard page; said once per
/// allocation, for the first 64.
#[cfg(feature = "diagnostics")]
fn note_guard_page(src: *const u8, len: usize, info: &MEMORY_BASIC_INFORMATION) {
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let allocation = info.AllocationBase as usize;
    let mut seen = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if seen.len() >= 64 || seen.contains(&allocation) {
        return;
    }
    seen.push(allocation);
    let (region_base, region_size) = (info.BaseAddress as usize, info.RegionSize);
    tracing::debug!(
        copy = format_args!("{:#x}+{len:#x}", src as usize),
        region = format_args!("{region_base:#x}+{region_size:#x}"),
        allocation = format_args!("{allocation:#x}"),
        "title memory copies: a copy spans a guard page, read as zeros (said once per allocation, the first 64)"
    );
}

/// Reads around whatever is unmapped a granule, then a page, at a time;
/// what cannot be read becomes zeros.
fn read_by_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    let base = src as usize;
    let into = |at: usize| dst.wrapping_add(at - base);
    granule_then_page(
        base,
        len,
        |at, n| read_to(at as *const u8, into(at), n, in_place),
        |at, n| {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: inside the destination, which is mapped.
            unsafe { into(at).write_bytes(0, n) };
        },
    );
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(from: *const u8, into: &mut [u8]) -> bool {
    note_read_of_taken(from, into.len());
    read_title(from, into)
}

/// [`read_into`] without the count of reads inside buffers the card owns:
/// for the one reader meant to read them, the upload of a taken buffer's
/// bytes to its copy on the card (`crate::shadow`).
pub(crate) fn read_title(from: *const u8, into: &mut [u8]) -> bool {
    let n = into.len();
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(from as usize, n);
    read(from, into.as_mut_ptr(), n)
}

/// Copies `len` bytes from `src` into memory of ours at `dst`, unless a
/// source page is not readable.
fn read(from: *const u8, into: *mut u8, n: usize) -> bool {
    read_to(from, into, n, true)
}

/// [`read`]; in place (`crate::safecopy`, no call into the system) only
/// with `in_place`, where the destination is memory of ours, and where the
/// source is known readable; through the kernel otherwise.
fn read_to(from: *const u8, into: *mut u8, n: usize, into_ours: bool) -> bool {
    if into_ours {
        if crate::safecopy::read(from, into, n) {
            return true;
        }
    } else {
        crate::safecopy::not_in_place(0, n);
        crate::safecopy::step_read(crate::safecopy::how::TITLE_DST);
    }
    let mut moved = 0usize;
    // Timed by `crate::vmcalls` in diagnostics builds.
    let status = crate::vmcalls::timed(
        // SAFETY: the destination is `n` bytes of mapped writable memory;
        // the kernel checks the source.
        || unsafe {
            ReadProcessMemory(GetCurrentProcess(), from.cast(), into.cast(), n, &mut moved)
        },
        |_status| crate::vmcalls::VmCall::KernelRead,
    );
    status != 0
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory: an NTSTATUS, negative
    /// when a page of the range is missing or not writable. It changes no
    /// protection.
    fn NtWriteVirtualMemory(
        target_process: *mut std::ffi::c_void,
        target_address: *mut std::ffi::c_void,
        source: *const std::ffi::c_void,
        byte_count: usize,
        bytes_written: *mut usize,
    ) -> i32;
}

/// Whether this process runs under Wine, told by ntdll exporting
/// `wine_get_version`.
pub(crate) fn on_wine() -> bool {
    static UNDER_WINE: OnceLock<bool> = OnceLock::new();
    *UNDER_WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: lookups in ntdll, which every process has loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            if ntdll.is_null() {
                return false;
            }
            GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Puts host memory back into title memory after a submission (what
/// shaders wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    let base = dst as usize;
    // Under Wine a write into our own process (`NtWriteVirtualMemory`,
    // `WriteProcessMemory`) is a wineserver request, thousands a second in
    // gameplay behind one busy server thread, while a read of our own
    // process is copied in place after a check that its destination is
    // writable. So under Wine we read from the host copy into the title's
    // page instead.
    let through_read = on_wine();
    let put = |at: usize, n: usize| -> bool {
        let from = src.wrapping_add(at - base);
        let mut written = 0;
        if through_read {
            // SAFETY: reads our mapped host copy; Wine makes sure the target
            // page is writable before it copies.
            let status = unsafe {
                ReadProcessMemory(GetCurrentProcess(), from.cast(), at as _, n, &mut written)
            };
            return status != 0;
        }
        // Elsewhere the kernel's own call rather than `WriteProcessMemory`,
        // which first asks what the pages are, as `VirtualQuery` does:
        // putting back what shaders wrote cost 1.2-1.9 s a frame for 430-800
        // pieces that way, 2 ms each whatever their size.
        // SAFETY: reads our mapped host copy; the kernel writes only pages
        // it can (the caller lifted the watch guards with
        // `crate::watch::writing`).
        let status = unsafe {
            NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut written)
        };
        status >= 0
    };
    // Timed by `crate::vmcalls` in diagnostics builds.
    let put = |at: usize, n: usize| {
        crate::vmcalls::timed(|| put(at, n), |_status| crate::vmcalls::VmCall::KernelWrite)
    };
    if len == 0 || put(base, len) {
        return;
    }
    granule_then_page(base, len, put, |at, n| {
        crate::shadow::race(7, || {
            format!("our write into title memory at {at:#x}+{n:#x} failed")
        });
    });
}
