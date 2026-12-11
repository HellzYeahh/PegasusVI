//! What a list's bottom-of-pipe writes store once the list has run.

use std::sync::atomic::{AtomicU64, Ordering};

/// Ticks per second of the GPU clock the title reads ([`Written::GpuClock`]
/// and the queue's timestamp frequency).
pub(super) const GPU_TICKS_PER_SECOND: u64 = 100_000_000;

/// The value a bottom-of-pipe write stores.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    /// A plain value.
    Value(u64),
    /// The GPU clock: [`GPU_TICKS_PER_SECOND`] ticks per second since the
    /// first such write. Our GPU work keeps the CPU's time.
    GpuClock,
    /// The CPU's performance counter.
    CpuClock,
    /// The qword at this address, in a mapped host buffer the list keeps, as
    /// the list's work left it (the compacted size of a host structure).
    MappedQword(usize),
    /// What the title query at this address (`crate::query`) answers, once
    /// the lists counting for it have run.
    QueryAnswer(usize),
    /// This value, into the layer's own memory rather than the title's (the
    /// answers `crate::query` keeps).
    OwnValue(u64),
    /// Into the layer's own memory: the qword there plus the qword at this
    /// address of a mapped host buffer the list keeps (a host query's count).
    OwnPlusMapped(usize),
}

impl Written {
    /// Stores the value at `at`: its low 4 bytes when `bytes` is 4, all 8
    /// otherwise. Writes into the layer's own memory ([`Written::OwnValue`],
    /// [`Written::OwnPlusMapped`]) are atomic, and no one watching the title's memory
    /// hears of them.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::OwnValue(word) => {
                own_word(at).store(word, Ordering::Relaxed);
                return;
            }
            Written::OwnPlusMapped(source) => {
                own_word(at).fetch_add(mapped_qword(source), Ordering::Relaxed);
                return;
            }
            Written::Value(v) => v,
            Written::GpuClock => gpu_clock(),
            Written::CpuClock => cpu_clock(),
            Written::MappedQword(source) => mapped_qword(source),
            Written::QueryAnswer(query_at) => crate::query::landed(query_at),
        };
        // SAFETY: the title names GPU memory it can write, which is ours too.
        unsafe {
            match bytes {
                4 => at.cast::<u32>().write_unaligned(value as u32),
                _ => at.cast::<u64>().write_unaligned(value),
            }
        }
        // A write into a live piece's system copy, which the piece does not
        // see (counted).
        let spot = at as usize;
        #[cfg(feature = "diagnostics")]
        crate::pieces::ours(spot, bytes, crate::pieces::OwnWrite::BottomOfPipe);
        // Likewise into the heap fed in the card's memory.
        crate::heapfeed::layer_wrote(spot, bytes);
    }
}

/// The layer's own word at `at`: an aligned qword that lives as long as the
/// list that writes it.
fn own_word<'a>(at: *mut u8) -> &'a AtomicU64 {
    // SAFETY: as above.
    unsafe { &*at.cast::<AtomicU64>() }
}

/// The qword at `source`, in a mapped host buffer the list keeps until its
/// reset, read as the card left it.
fn mapped_qword(source: usize) -> u64 {
    // SAFETY: as above; the mapping outlives the list's writes.
    unsafe { std::ptr::read_volatile(source as *const u64) }
}

fn gpu_clock() -> u64 {
    static ZERO: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let since = ZERO.get_or_init(std::time::Instant::now).elapsed();
    let nanos_per_tick = 1_000_000_000 / u128::from(GPU_TICKS_PER_SECOND);
    (since.as_nanos() / nanos_per_tick) as u64
}

fn cpu_clock() -> u64 {
    let mut ticks = 0i64;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut ticks) };
    ticks as u64
}
