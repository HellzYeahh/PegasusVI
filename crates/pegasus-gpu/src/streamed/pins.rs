//! Tests of streamed chunks through the functions the front end calls.
//! The pager's windows are one value for the whole process, so everything
//! that tells them is in one test.

use super::heard::heard;
use super::*;
use crate::finals::{FinalKind, in_class};

const CPU: usize = 0x7D00_0000_0000;
const GPU: usize = 0x7E00_0000_0000;
const SIZE: usize = 0x1000_0000;
/// A title address outside window A.
const OUTSIDE: usize = 0x7D80_0000_0000;

fn pager() -> PagerWindows {
    PagerWindows {
        cpu_window: CPU,
        span: SIZE,
        gpu_window: GPU,
    }
}

#[test]
fn window_a_moves_to_window_b() {
    let w = PagerWindows {
        cpu_window: 0x1000,
        span: 0x100,
        gpu_window: 0x9000,
    };
    assert_eq!(w.bound(0xFFF), 0xFFF);
    assert_eq!(w.bound(0x1000), 0x9000);
    assert_eq!(w.bound(0x10FF), 0x90FF);
    assert_eq!(w.bound(0x1100), 0x1100);
    assert_eq!(w.bound(0), 0);
    assert_eq!(w.bound(usize::MAX), usize::MAX);
    // No window: nothing moves.
    let none = PagerWindows {
        cpu_window: 0x1000,
        span: 0,
        gpu_window: 0x9000,
    };
    assert_eq!(none.bound(0x1000), 0x1000);
    // Window B below window A.
    let down = PagerWindows {
        cpu_window: 0x9000,
        span: 0x1000,
        gpu_window: 0x1000,
    };
    assert_eq!(down.bound(0x9800), 0x1800);
}

#[test]
fn placements_and_releases_make_and_end_final_ranges() {
    let w = pager();

    // Placed chunks are final at their window-B address; empty entries and
    // ones whose end overflows are passed over; a chunk outside window A
    // stays where it is.
    placed(
        w,
        &[
            (CPU + 0x1000, 0x2000),
            (0, 0x10),
            (CPU + 0x5000, 0),
            (OUTSIDE, 0x1000),
            (usize::MAX - 4, 0x10),
        ],
    );
    assert!(in_class(FinalKind::StreamedChunk, GPU + 0x1000));
    assert!(in_class(FinalKind::StreamedChunk, GPU + 0x2FFF));
    assert!(!in_class(FinalKind::StreamedChunk, GPU + 0x3000));
    assert!(!in_class(FinalKind::StreamedChunk, CPU + 0x1000));
    assert!(!in_class(FinalKind::StreamedChunk, GPU + 0x5000));
    assert!(!in_class(FinalKind::StreamedChunk, 5));
    assert!(!in_class(FinalKind::StreamedChunk, usize::MAX - 1));
    assert!(in_class(FinalKind::StreamedChunk, OUTSIDE + 0xFFF));

    // The windows told are kept: our writes in window A find the twin.
    assert_eq!(alias(CPU + 0x1000), Some(GPU + 0x1000));
    assert_eq!(alias(CPU), Some(GPU));
    assert_eq!(alias(CPU - 1), None);
    assert_eq!(alias(CPU + SIZE), None);
    assert_eq!(alias(OUTSIDE), None);

    // A chunk's range has the title's (window A) address as its origin,
    // and a new generation per placement.
    // (`meeting` is a diagnostics function.)
    placed(w, &[(CPU + 0x8000, 0x1000)]);
    #[cfg(feature = "diagnostics")]
    let generation_then = {
        let found = crate::finals::meeting(GPU + 0x8000, GPU + 0x8001);
        assert_eq!(found.len(), 1);
        assert_eq!(
            (found[0].lo, found[0].hi, found[0].base),
            (GPU + 0x8000, GPU + 0x9000, CPU + 0x8000)
        );
        assert_eq!(found[0].class, FinalKind::StreamedChunk);
        found[0].epoch
    };
    placed(w, &[(CPU + 0x8000, 0x1000)]);
    assert!(in_class(FinalKind::StreamedChunk, GPU + 0x8FFF));
    #[cfg(feature = "diagnostics")]
    assert!(crate::finals::meeting(GPU + 0x8000, GPU + 0x8001)[0].epoch > generation_then);

    // A placement over part of a final range replaces it whole.
    placed(w, &[(CPU + 0x2000, 0x2000)]);
    assert!(!in_class(FinalKind::StreamedChunk, GPU + 0x1000));
    assert!(in_class(FinalKind::StreamedChunk, GPU + 0x3FFF));

    // Releases end what they touch; a release of no bytes touches one.
    released(w, CPU + 0x2000, 0x2000, ChunkRelease::SingleChunk);
    assert!(!in_class(FinalKind::StreamedChunk, GPU + 0x2000));
    released(w, OUTSIDE + 0xFFF, 0, ChunkRelease::MapReturn);
    assert!(!in_class(FinalKind::StreamedChunk, OUTSIDE));
    // Nothing final there: nothing ends.
    released(w, CPU + 0x9_0000, 0x100, ChunkRelease::SingleChunk);

    // A fill with no copy or no bytes tells nothing, not even the windows.
    let w2 = PagerWindows {
        cpu_window: 0x7F00_0000_0000,
        span: 0x10_0000,
        gpu_window: 0x7F80_0000_0000,
    };
    filled(w2, 0, 0x40);
    filled(w2, 0x1234_0000, 0);
    assert_eq!(alias(CPU + 0x10), Some(GPU + 0x10));
    let told = heard(|| filled(w2, 0x1234_0000, 0x40)).len();
    assert_eq!(alias(CPU + 0x10), None);
    assert_eq!(alias(w2.cpu_window + 0x10), Some(w2.gpu_window + 0x10));
    // New windows are logged once; the same again are not.
    let again = heard(|| filled(w2, 0x1234_0000, 0x40)).len();
    assert_eq!(told, again + 1);

    #[cfg(feature = "diagnostics")]
    frame_lines();
}

/// The frame lines after the test above: four placements and three
/// releases told, of which one release and one release in a map ended a
/// range. Other tests may make and end streamed ranges at the same time,
/// so those counts are at least ours.
#[cfg(feature = "diagnostics")]
fn frame_lines() {
    use super::heard::{numbers, rates};
    let lines = heard(|| report(1.0));
    let checked = crate::finals::check::on(FinalKind::StreamedChunk);
    assert_eq!(lines.len(), if checked { 4 } else { 3 }, "{lines:?}");
    let r = rates(&lines[0]);
    assert_eq!(r.len(), 11, "{}", lines[0]);
    assert_eq!(r[1], 4.0, "placements told");
    assert!(r[2] >= 5.0, "ranges made");
    assert!(r[3] >= 0.01, "bytes made");
    assert_eq!(r[4], 3.0, "releases told");
    assert!(r[5] >= 2.0, "ranges replaced");
    assert_eq!(r[6], 1.0, "ended by a release");
    assert_eq!(r[7], 1.0, "ended by a release in a map");
    assert_eq!(numbers(&lines[1]).len(), 13, "{}", lines[1]);
    assert_eq!(rates(&lines[2]).len(), 5, "{}", lines[2]);
    // Taken: the next report counts nothing told.
    let r = rates(&heard(|| report(1.0))[0]);
    assert_eq!((r[1], r[4], r[6], r[7]), (0.0, 0.0, 0.0, 0.0));
}

#[test]
fn given_up_pages_stay_committed() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const LEN: usize = 0x3000;
    // SAFETY: a fresh private allocation, freed below.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            LEN,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(base, 0);
    // SAFETY: committed and writable.
    unsafe { std::ptr::write_bytes(base as *mut u8, 0xAB, LEN) };
    let before = crate::mips::returned_bytes();
    give_up(&[]);
    give_up(&[(base, base + 0x1000), (base + 0x2000, base + 0x3000)]);
    assert!(crate::mips::returned_bytes() >= before + 0x2000);
    // The page between keeps its bytes; all stay committed: writes and
    // reads work.
    // SAFETY: as above.
    unsafe {
        assert_eq!(*((base + 0x1800) as *const u8), 0xAB);
        std::ptr::write_bytes(base as *mut u8, 1, LEN);
        assert_eq!(*(base as *const u8), 1);
        assert_eq!(VirtualFree(base as *mut _, 0, MEM_RELEASE), 1);
    }
}
