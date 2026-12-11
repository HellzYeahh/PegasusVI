//! The title's side of the allocator: its lock and the counters it reads.

use super::Title;
use std::sync::OnceLock;

static INSTALLED: OnceLock<Title> = OnceLock::new();

pub(super) fn set(title: Title) {
    let _ = INSTALLED.set(title);
}

/// The title's addresses; the front end installs them before the title can call in.
pub(super) fn get() -> &'static Title {
    match INSTALLED.get() {
        Some(title) => title,
        None => panic!("streamed memory: the pager was called before the front end installed it"),
    }
}

/// Calls one of the title's lock functions on its lock.
fn call(function: usize, lock: usize) {
    // SAFETY: `function` is the title's lock or unlock function, which takes the lock's address
    // and returns nothing, called as the pager calls it.
    let function = unsafe { std::mem::transmute::<usize, extern "system" fn(usize)>(function) };
    function(lock);
}

pub(super) fn read(at: usize) -> u64 {
    // SAFETY: one of the title's u64 counters, in its mapped image.
    unsafe { std::ptr::read_volatile(at as *const u64) }
}

pub(super) fn write(at: usize, value: u64) {
    // SAFETY: one of the title's u64 counters, in its mapped image.
    unsafe { std::ptr::write_volatile(at as *mut u64, value) }
}

/// The title's pager lock, held from [`TitleLock::acquire`] until the value is dropped. The
/// counters are only touched through it, as the pager touches them.
pub(super) struct TitleLock {
    title: &'static Title,
}

impl TitleLock {
    pub(super) fn acquire() -> TitleLock {
        let title = get();
        call(title.lock_call, title.lock_global);
        TitleLock { title }
    }

    /// `g_mem_stream_pool_used`.
    pub(super) fn used(&self) -> u64 {
        read(self.title.bytes_used)
    }

    pub(super) fn set_used(&self, bytes: u64) {
        write(self.title.bytes_used, bytes);
    }

    /// `g_mem_stream_pool_budget`.
    pub(super) fn budget(&self) -> u64 {
        read(self.title.byte_budget)
    }

    /// Sets `g_mem_stream_starved`, which makes the title's fit thin its streaming.
    pub(super) fn starve(&self) {
        // SAFETY: the title's flag, one byte in its image.
        unsafe { std::ptr::write_volatile(self.title.starved_count as *mut u8, 1) }
    }

    /// Raises the title's peak to the used count if it is below it.
    pub(super) fn raise_peak(&self) {
        let now = self.used();
        if read(self.title.peak_bytes) < now {
            write(self.title.peak_bytes, now);
        }
    }
}

impl Drop for TitleLock {
    fn drop(&mut self) {
        call(self.title.unlock_call, self.title.lock_global);
    }
}
