//! On-demand and scheduled stack-trace dumping for every peer thread in the process.
//!
//! Setting `PEGASUS_STACKS=<sec>[,<sec>...]` schedules background stack dumps at
//! the requested offsets after [`dump_stacks_on_schedule`], printing each thread's
//! unwound frames as `module+rva` to aid deadlock and stall investigations.

use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading as wdk_thr;
use windows_sys::Win32::{
    Foundation as win_base,
    System::{
        Diagnostics::{Debug as win_dbg, ToolHelp as win_th},
        Threading as win_thr,
    },
};

use crate::crash::{Aligned16, MAX_FRAMES, locate, unwind_into};

/// Mirrors `THREAD_BASIC_INFORMATION` from the Windows WDK.
#[repr(C)]
struct NtThreadBasicInfo {
    exit_status: i32,
    teb_base: *const usize,
    client_id: [usize; 2],
    affinity_mask: usize,
    priority: i32,
    base_priority: i32,
}

impl NtThreadBasicInfo {
    const fn zeroed() -> Self {
        Self {
            exit_status: 0,
            teb_base: std::ptr::null(),
            client_id: [0; 2],
            affinity_mask: 0,
            priority: 0,
            base_priority: 0,
        }
    }
}

/// Owned Win32 handle automatically closed on drop.
struct ScopedHandle(win_base::HANDLE);

impl ScopedHandle {
    fn from_raw(handle: win_base::HANDLE) -> Option<Self> {
        if handle.is_null() || handle == win_base::INVALID_HANDLE_VALUE {
            None
        } else {
            Some(Self(handle))
        }
    }

    fn raw(&self) -> win_base::HANDLE {
        self.0
    }
}

impl Drop for ScopedHandle {
    fn drop(&mut self) {
        // SAFETY: handle was validated non-null and non-INVALID_HANDLE_VALUE in `from_raw`.
        unsafe { win_base::CloseHandle(self.0) };
    }
}

struct CapturedThreadStack {
    frames: Vec<u64>,
    priority: i32,
    base_priority: i32,
}

/// Parses `PEGASUS_STACKS` (comma-separated second offsets) and spawns a worker
/// thread that invokes [`dump_stacks`] at each requested elapsed instant.
pub fn dump_stacks_on_schedule() {
    let Ok(spec) = pegasus_core::env::var("PEGASUS_STACKS") else {
        return;
    };
    let schedule = parse_schedule_delays(&spec);
    if schedule.is_empty() {
        return;
    }
    let origin = Instant::now();
    std::thread::spawn(move || {
        for target_delay in schedule {
            let remaining = target_delay.saturating_sub(origin.elapsed());
            if !remaining.is_zero() {
                std::thread::sleep(remaining);
            }
            dump_stacks();
        }
    });
}

fn parse_schedule_delays(raw: &str) -> Vec<Duration> {
    let mut secs: Vec<f64> = raw
        .split(',')
        .filter_map(|token| token.trim().parse::<f64>().ok())
        .filter(|val| val.is_finite())
        .map(|val| val.max(0.0))
        .collect();
    secs.sort_by(f64::total_cmp);
    secs.into_iter().map(Duration::from_secs_f64).collect()
}

/// Suspends each peer thread briefly, captures and unwinds its stack into a
/// pre-allocated buffer (avoiding heap allocation while the peer is suspended),
/// and prints all frames as `module+rva` to stderr.
pub fn dump_stacks() {
    // SAFETY: plain process/thread ID queries.
    let (self_tid, current_pid) = unsafe {
        (
            win_thr::GetCurrentThreadId(),
            win_thr::GetCurrentProcessId(),
        )
    };
    let Some(peer_tids) = collect_peer_thread_ids(current_pid, self_tid) else {
        return;
    };

    eprintln!("pegasus: stacks of {} threads", peer_tids.len());
    let access_mask = win_thr::THREAD_SUSPEND_RESUME
        | win_thr::THREAD_GET_CONTEXT
        | win_thr::THREAD_QUERY_INFORMATION;
    for tid in peer_tids {
        // SAFETY: opens a thread owned by the current process.
        let Some(handle) =
            ScopedHandle::from_raw(unsafe { win_thr::OpenThread(access_mask, 0, tid) })
        else {
            continue;
        };
        let captured = sample_thread_stack(handle.raw());
        let label = read_thread_description(handle.raw());
        let start_va = read_thread_start_va(handle.raw());
        eprintln!(
            "  thread {tid} \"{label}\" start {} priority {} (base {})",
            locate(start_va),
            captured.priority,
            captured.base_priority
        );
        for (idx, ip) in captured.frames.into_iter().enumerate() {
            eprintln!("    #{idx:<2} {}", locate(ip as usize));
        }
    }
}

fn collect_peer_thread_ids(owner_pid: u32, exclude_tid: u32) -> Option<Vec<u32>> {
    // SAFETY: requests a process-wide thread snapshot from Win32 ToolHelp.
    let snap = ScopedHandle::from_raw(unsafe {
        win_th::CreateToolhelp32Snapshot(win_th::TH32CS_SNAPTHREAD, 0)
    })?;
    let mut tids = Vec::new();
    // SAFETY: `THREADENTRY32` is plain old data; `dwSize` is initialized before use.
    let mut entry: win_th::THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<win_th::THREADENTRY32>() as u32;

    // SAFETY: valid snapshot handle and sized entry struct.
    let mut ok = unsafe { win_th::Thread32First(snap.raw(), &mut entry) } != 0;
    while ok {
        if entry.th32OwnerProcessID == owner_pid && entry.th32ThreadID != exclude_tid {
            tids.push(entry.th32ThreadID);
        }
        // SAFETY: advancing ToolHelp enumeration.
        ok = unsafe { win_th::Thread32Next(snap.raw(), &mut entry) } != 0;
    }
    Some(tids)
}

fn sample_thread_stack(thread_handle: win_base::HANDLE) -> CapturedThreadStack {
    // Pre-allocate before suspending the target thread so unwinding never blocks on the heap lock.
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    let mut basic = NtThreadBasicInfo::zeroed();

    // SAFETY: queries `ThreadBasicInformation` into a WDK-compatible struct.
    let nt_status = unsafe {
        wdk_thr::NtQueryInformationThread(
            thread_handle,
            wdk_thr::ThreadBasicInformation,
            (&raw mut basic).cast::<c_void>(),
            size_of::<NtThreadBasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if nt_status != 0 || basic.teb_base.is_null() {
        return CapturedThreadStack {
            frames,
            priority: 0,
            base_priority: 0,
        };
    }

    // `NT_TIB` at the start of TEB stores StackBase at +0x08 and StackLimit at +0x10.
    // SAFETY: `teb_base` belongs to a live thread in this process.
    let (stack_high, stack_low) =
        unsafe { (basic.teb_base.add(1).read(), basic.teb_base.add(2).read()) };

    // SAFETY: zero-initialized 16-byte aligned `CONTEXT` required by `GetThreadContext`.
    let mut ctx = Aligned16(unsafe { std::mem::zeroed::<win_dbg::CONTEXT>() });
    ctx.0.ContextFlags = win_dbg::CONTEXT_FULL_AMD64;

    // SAFETY: suspends a peer thread, captures context and unwinds without allocating, then resumes.
    unsafe {
        if win_thr::SuspendThread(thread_handle) != u32::MAX {
            if win_dbg::GetThreadContext(thread_handle, &mut ctx.0) != 0 {
                unwind_into(ctx.0, stack_low, stack_high, &mut frames);
            }
            win_thr::ResumeThread(thread_handle);
        }
    }

    CapturedThreadStack {
        frames,
        priority: basic.priority,
        base_priority: basic.base_priority,
    }
}

fn read_thread_start_va(thread_handle: win_base::HANDLE) -> usize {
    let mut start_va = 0usize;
    // SAFETY: writes one pointer-sized Win32 start address.
    unsafe {
        wdk_thr::NtQueryInformationThread(
            thread_handle,
            wdk_thr::ThreadQuerySetWin32StartAddress,
            (&raw mut start_va).cast::<c_void>(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        );
    }
    start_va
}

fn read_thread_description(thread_handle: win_base::HANDLE) -> String {
    let mut wide_ptr = std::ptr::null_mut::<u16>();
    // SAFETY: `GetThreadDescription` allocates a NUL-terminated UTF-16 buffer freed via `LocalFree`.
    let hr = unsafe { win_thr::GetThreadDescription(thread_handle, &mut wide_ptr) };
    if hr < 0 || wide_ptr.is_null() {
        return String::new();
    }
    // SAFETY: `wide_ptr` is NUL-terminated and owned by this caller until `LocalFree`.
    let label = unsafe {
        let mut len = 0usize;
        while *wide_ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(wide_ptr, len))
    };
    // SAFETY: releases buffer allocated by `GetThreadDescription`.
    unsafe { win_base::LocalFree(wide_ptr.cast::<c_void>()) };
    label
}

#[cfg(test)]
mod stack_dump_tests {
    use super::{Duration, collect_peer_thread_ids, parse_schedule_delays, win_thr};

    #[test]
    fn schedule_parser_sorts_clamps_and_ignores_invalid_tokens() {
        let parsed = parse_schedule_delays(" 10, -2.5, bad, NaN, 1.5, inf, 0.25 ");
        assert_eq!(
            parsed,
            vec![
                Duration::from_secs_f64(0.0),
                Duration::from_secs_f64(0.25),
                Duration::from_secs_f64(1.5),
                Duration::from_secs_f64(10.0),
            ]
        );
        assert!(parse_schedule_delays("   ").is_empty());
    }

    #[test]
    fn peer_thread_snapshot_excludes_caller() {
        // SAFETY: plain OS queries.
        let (me, pid) = unsafe {
            (
                win_thr::GetCurrentThreadId(),
                win_thr::GetCurrentProcessId(),
            )
        };
        let peers = collect_peer_thread_ids(pid, me).expect("ToolHelp snapshot succeeds");
        assert!(!peers.contains(&me));
    }
}
