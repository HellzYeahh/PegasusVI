//! Pins for the reads and writes of title memory: what lands where when
//! part of a range is not mapped, is a guard page, or is all there.
//! Title memory is stood in for by regions of our own with holes made in
//! them.

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc,
    VirtualFree,
};

use super::*;

const PAGE: usize = 4 << 10;
const CHUNK: usize = 64 << 10;

/// A reserved region of `len` bytes, committed read-write and filled with
/// a pattern; released on drop.
struct Region {
    base: *mut u8,
    len: usize,
}

impl Region {
    fn new(len: usize, seed: u8) -> Self {
        // SAFETY: a fresh region of our own.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let base = base.cast::<u8>();
        for i in 0..len {
            // SAFETY: inside the committed region.
            unsafe { *base.add(i) = pattern(seed, i) };
        }
        Self { base, len }
    }

    /// Takes `[at, at + n)` out of the region (no longer mapped).
    fn hole(&self, at: usize, n: usize) {
        // SAFETY: a page-aligned range inside the region.
        assert!(unsafe { VirtualFree(self.base.add(at).cast(), n, MEM_DECOMMIT) } != 0);
    }

    /// Makes `[at, at + n)` guard pages.
    fn guard(&self, at: usize, n: usize) {
        let mut old = 0;
        // SAFETY: a page-aligned committed range inside the region.
        let ok = unsafe {
            windows_sys::Win32::System::Memory::VirtualProtect(
                self.base.add(at).cast(),
                n,
                PAGE_READWRITE | PAGE_GUARD,
                &mut old,
            )
        };
        assert!(ok != 0);
    }

    fn byte(&self, i: usize) -> u8 {
        assert!(i < self.len);
        // SAFETY: inside the region, at a committed page (the caller's
        // business).
        unsafe { *self.base.add(i) }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: our own region.
        unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
    }
}

fn pattern(seed: u8, i: usize) -> u8 {
    (i as u8)
        .wrapping_mul(31)
        .wrapping_add(seed)
        .wrapping_add((i >> 12) as u8)
}

#[test]
fn pieces_are_cut_at_multiples_of_the_step() {
    let mut cuts: Vec<(usize, usize)> = pieces(0x1_0010, 0x2_0000, 0x1_0000).collect();
    assert_eq!(
        cuts,
        [(0x1_0010, 0xfff0), (0x2_0000, 0x1_0000), (0x3_0000, 0x10)]
    );
    cuts = pieces(0x2000, 0x1000, 0x1000).collect();
    assert_eq!(cuts, [(0x2000, 0x1000)]);
    cuts = pieces(0x2000, 0, 0x1000).collect();
    assert!(cuts.is_empty());
}

#[test]
fn a_whole_read_copies_everything() {
    let src = Region::new(3 * CHUNK, 7);
    let mut out = vec![0u8; 3 * CHUNK];
    assert!(read_into(src.base, &mut out));
    assert!(out.iter().enumerate().all(|(i, &b)| b == pattern(7, i)));
    let mut some = vec![0u8; 100];
    assert!(read_title(src.base.wrapping_add(5), &mut some));
    assert!(
        some.iter()
            .enumerate()
            .all(|(i, &b)| b == pattern(7, i + 5))
    );
}

#[test]
fn a_read_with_a_hole_says_so() {
    let src = Region::new(3 * CHUNK, 9);
    src.hole(CHUNK, PAGE);
    let mut out = vec![0xaau8; 3 * CHUNK];
    assert!(!read_into(src.base, &mut out));
    // Before the hole is fine on its own.
    let mut head = vec![0u8; CHUNK];
    assert!(read_into(src.base, &mut head));
}

/// A big copy into host memory around a hole: the hole reads as zeros,
/// all else as it is.
#[test]
fn a_big_host_copy_zeroes_only_the_holes() {
    let src = Region::new(4 * CHUNK, 3);
    src.hole(CHUNK + PAGE, 2 * PAGE);
    src.hole(3 * CHUNK, CHUNK);
    let dst = Region::new(4 * CHUNK, 0x55);
    copy_mapped(dst.base, src.base, 4 * CHUNK, false);
    for i in 0..4 * CHUNK {
        let hole = (CHUNK + PAGE..CHUNK + 3 * PAGE).contains(&i) || i >= 3 * CHUNK;
        let want = if hole { 0 } else { pattern(3, i) };
        assert_eq!(dst.byte(i), want, "byte {i:#x}");
    }
}

/// A small copy (under 64 KiB) takes the page-by-page way: the same result.
#[test]
fn a_small_host_copy_zeroes_only_the_holes() {
    let src = Region::new(CHUNK, 4);
    src.hole(2 * PAGE, PAGE);
    let dst = Region::new(CHUNK, 0x66);
    let off = 100;
    let len = 5 * PAGE;
    copy_mapped(
        dst.base.wrapping_add(off),
        src.base.wrapping_add(off),
        len,
        false,
    );
    for i in 0..CHUNK {
        let want = if !(off..off + len).contains(&i) {
            pattern(0x66, i)
        } else if (2 * PAGE..3 * PAGE).contains(&i) {
            0
        } else {
            pattern(4, i)
        };
        assert_eq!(dst.byte(i), want, "byte {i:#x}");
    }
}

/// Guard pages in a big host copy read as zeros and stay guard pages.
#[test]
fn guard_pages_read_as_zeros_untouched() {
    let src = Region::new(2 * CHUNK, 5);
    src.guard(PAGE, PAGE);
    let dst = Region::new(2 * CHUNK, 0x77);
    copy_mapped(dst.base, src.base, 2 * CHUNK, false);
    for i in 0..2 * CHUNK {
        let want = if (PAGE..2 * PAGE).contains(&i) {
            0
        } else {
            pattern(5, i)
        };
        assert_eq!(dst.byte(i), want, "byte {i:#x}");
    }
    // Still a guard page: the copy did not take the guard off.
    let mut region: windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION =
        unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own region.
    unsafe {
        windows_sys::Win32::System::Memory::VirtualQuery(
            src.base.add(PAGE).cast(),
            &mut region,
            size_of_val(&region),
        )
    };
    assert_ne!(region.Protect & PAGE_GUARD, 0);
}

/// A title destination that is not all mapped is left alone.
#[test]
fn a_title_destination_with_a_hole_is_left_alone() {
    let src = Region::new(2 * CHUNK, 6);
    let dst = Region::new(2 * CHUNK, 0x11);
    dst.hole(CHUNK, PAGE);
    copy_mapped(dst.base, src.base, 2 * CHUNK, true);
    for i in (0..CHUNK).chain(CHUNK + PAGE..2 * CHUNK) {
        let b = dst.byte(i);
        // The kernel may have written the pages before the hole; nothing
        // after it changes.
        if i >= CHUNK {
            assert_eq!(b, pattern(0x11, i), "byte {i:#x}");
        } else {
            assert!(b == pattern(0x11, i) || b == pattern(6, i), "byte {i:#x}");
        }
    }
}

/// A title destination all mapped takes the whole copy.
#[test]
fn a_mapped_title_destination_takes_the_copy() {
    let src = Region::new(CHUNK, 8);
    let dst = Region::new(CHUNK, 0x22);
    copy_mapped(dst.base.wrapping_add(10), src.base, CHUNK - 10, true);
    for i in 0..CHUNK {
        let want = if i < 10 {
            pattern(0x22, i)
        } else {
            pattern(8, i - 10)
        };
        assert_eq!(dst.byte(i), want, "byte {i:#x}");
    }
    // Nothing to copy: nothing changes.
    copy_mapped(dst.base, src.base, 0, true);
    assert_eq!(dst.byte(0), pattern(0x22, 0));
}

/// Writing back what shaders wrote skips the pages that are not mapped and
/// writes all others.
#[test]
fn a_write_back_skips_holes() {
    let src = Region::new(3 * CHUNK, 12);
    let dst = Region::new(3 * CHUNK, 0x33);
    dst.hole(CHUNK + 2 * PAGE, PAGE);
    write_mapped(dst.base, src.base, 3 * CHUNK);
    for i in 0..3 * CHUNK {
        if (CHUNK + 2 * PAGE..CHUNK + 3 * PAGE).contains(&i) {
            continue;
        }
        assert_eq!(dst.byte(i), pattern(12, i), "byte {i:#x}");
    }
    // A whole range, and an empty one.
    let dst = Region::new(CHUNK, 0x44);
    write_mapped(dst.base.wrapping_add(1), src.base, CHUNK - 1);
    assert_eq!(dst.byte(0), pattern(0x44, 0));
    assert!((1..CHUNK).all(|i| dst.byte(i) == pattern(12, i - 1)));
    write_mapped(dst.base, src.base.wrapping_add(7), 0);
    assert_eq!(dst.byte(0), pattern(0x44, 0));
}
