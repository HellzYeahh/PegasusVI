//! Process-wide tallies for the memory and frame-rate lines, and the
//! process's own memory as the system counts it.

use std::sync::atomic::AtomicU64;

use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Our own passes over the copies kept in the card's memory, since the last
/// frame-rate line: hash passes after changed ranges went up, the pieces
/// they hashed, and compare passes after a submission's lists ran.
pub(super) static CARD_PASSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Copies of title memory made while preparing submissions, since the last
/// frame-rate line: (microseconds, bytes).
pub(crate) static PREPARING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Host buffers made since the start, as pairs (how many, bytes): upload
/// heap buffers (staging, list scratch), buffers shared with the CPU (host
/// copies of title memory), buffers in the card's own memory (indirect
/// arguments, twins' copies). Set against [`ALIVE`] on the memory line, they
/// show how much was let go.
pub(crate) static MADE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What is alive now, for the memory line ([`MADE`] only ever grows: one
/// run made 42,607 upload buffers, 77.9 GB, in five minutes, and nothing
/// said how many lived):
/// 0. host lists;
/// 1. and 2. the lists' scratch chunks, and their bytes;
/// 3. and 4. of those, the ones no list holds, kept for the next list
///    (`super::scratch::Spare`), and their bytes;
/// 5. chunks taken from those kept instead of made, since the start;
/// 6. and 7. the lists' other upload buffers (texture data copied from
///    buffers, scratch too big for a chunk), and their bytes.
pub(crate) static ALIVE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Host lists, for the memory line:
/// 0. lists the host made since the start;
/// 1. preludes made: a list's second list, for its prelude or what runs
///    behind it, made the first time it needs one (`HostList::prelude`);
/// 2. in diagnostics builds, how far the process's private bytes grew while
///    lists were made (a list's cost in host objects and driver command
///    memory; one run had 631 lists alive, each with a prelude it might never
///    use);
/// 3. lists alive that were never reset: host sides of title lists the
///    title made and has not used yet (0.68 MB of private memory each in one
///    run, 431 MB for the 632 the title makes when it starts).
pub(crate) static LISTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `PROCESS_MEMORY_COUNTERS_EX2`, written out here: the size, the page
/// faults, six sizes of the working set and the pool quotas, then the
/// pagefile use, its peak and the private use, the private working set and
/// the shared commit. Its start is the short form, `PROCESS_MEMORY_COUNTERS`.
#[repr(C)]
#[derive(Default)]
struct MemoryCounters {
    size: u32,
    _faults: u32,
    _working_set_and_quotas: [usize; 6],
    pagefile_usage: usize,
    _peak_and_private: [usize; 2],
    resident_private: usize,
    _shared_commit_usage: u64,
}

/// The short form's size: every system fills that much.
const SHORT_FORM: u32 = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;

/// The long form's size, from Windows 10 22H2 on.
const LONG_FORM: u32 = size_of::<MemoryCounters>() as u32;

/// This process's counters, asked in the form `size` bytes long; and
/// whether the system filled them. What it did not fill stays 0.
fn read_counters(size: u32) -> (bool, MemoryCounters) {
    let mut counters = MemoryCounters {
        size,
        ..Default::default()
    };
    // SAFETY: our own process, and a structure at least `size` bytes long
    // that begins as the system's does.
    let filled =
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut counters).cast(), size) };
    (filled != 0, counters)
}

/// The process's private bytes (taken around the making of lists).
#[cfg(feature = "diagnostics")]
pub(crate) fn commit_bytes() -> u64 {
    read_counters(SHORT_FORM).1.pagefile_usage as u64
}

/// The process's private memory that is resident in the PC's memory (the
/// RAM row of the performance panel). On Windows the private bytes are more
/// than that: every committed page, touched or not, and all else charged
/// to the process's commit. The long form of the counters has the private
/// working set; where it is refused or left 0 (an older Windows; Wine, whose
/// private bytes are already the anonymous memory resident or swapped out)
/// the private bytes stand in.
pub(crate) fn resident_private_bytes() -> u64 {
    match read_counters(LONG_FORM) {
        (true, long) if long.resident_private != 0 => long.resident_private as u64,
        _ => read_counters(SHORT_FORM).1.pagefile_usage as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_long_form_extends_the_short_one() {
        if size_of::<usize>() != 8 {
            return;
        }
        assert_eq!(SHORT_FORM, 72);
        assert_eq!(LONG_FORM, 96);
        assert_eq!(
            std::mem::offset_of!(MemoryCounters, pagefile_usage),
            std::mem::offset_of!(PROCESS_MEMORY_COUNTERS, PagefileUsage)
        );
        assert_eq!(std::mem::offset_of!(MemoryCounters, resident_private), 80);
    }
}
