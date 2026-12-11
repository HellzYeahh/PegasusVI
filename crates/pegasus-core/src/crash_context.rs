//! Lock-free, allocation-free per-thread crash context breadcrumb.
//!
//! Stores a short UTF-8 description of the thread's current activity (for
//! example, which GPU pipeline is being compiled by the host driver) in a
//! fixed-size thread-local buffer so exception handlers running on that thread
//! can read it without locking or allocating.

use std::cell::UnsafeCell;
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering, compiler_fence};

/// Maximum breadcrumb length in bytes stored per thread.
pub const MAX_LEN: usize = 128;

struct BreadcrumbSlot {
    len: AtomicUsize,
    buf: UnsafeCell<[u8; MAX_LEN]>,
}

thread_local! {
    static SLOT: BreadcrumbSlot = const {
        BreadcrumbSlot {
            len: AtomicUsize::new(0),
            buf: UnsafeCell::new([0u8; MAX_LEN]),
        }
    };
}

/// Truncate `s` to at most `MAX_LEN` bytes on a valid UTF-8 boundary.
fn clamp_utf8(s: &str) -> &[u8] {
    if s.len() <= MAX_LEN {
        return s.as_bytes();
    }
    let mut end = MAX_LEN;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

/// Write `bytes` (valid UTF-8, `<= MAX_LEN`) into the current thread's slot,
/// returning the previous contents and byte length.
fn swap_slot(bytes: &[u8]) -> ([u8; MAX_LEN], usize) {
    let mut prev = [0u8; MAX_LEN];
    let mut prev_len = 0usize;
    let _ = SLOT.try_with(|slot| {
        let old_n = slot.len.load(Ordering::Acquire).min(MAX_LEN);
        if old_n > 0 {
            // SAFETY: `SLOT` is thread-local and `old_n <= MAX_LEN`.
            unsafe {
                let src = slot.buf.get().cast::<u8>().cast_const();
                std::ptr::copy_nonoverlapping(src, prev.as_mut_ptr(), old_n);
            }
            prev_len = old_n;
        }
        // Clear length before overwriting so a synchronous exception mid-copy
        // observes an empty breadcrumb instead of partially written UTF-8.
        slot.len.store(0, Ordering::Release);
        compiler_fence(Ordering::SeqCst);
        let new_n = bytes.len().min(MAX_LEN);
        if new_n > 0 {
            // SAFETY: `SLOT` is thread-local, `new_n <= MAX_LEN`, and `len` is 0.
            unsafe {
                let dst = slot.buf.get().cast::<u8>();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, new_n);
            }
        }
        compiler_fence(Ordering::SeqCst);
        slot.len.store(new_n, Ordering::Release);
    });
    (prev, prev_len)
}

/// Read the current thread's crash context into `out` without allocating or
/// taking locks. Returns `None` when no context is set or during thread exit.
pub fn current(out: &mut [u8; MAX_LEN]) -> Option<&str> {
    let mut len = 0usize;
    let _ = SLOT.try_with(|slot| {
        let n = slot.len.load(Ordering::Acquire).min(MAX_LEN);
        if n > 0 {
            // SAFETY: `SLOT` is thread-local; `n` bytes were written before
            // `slot.len` was published with `Release` + `SeqCst` compiler fence.
            unsafe {
                let src = slot.buf.get().cast::<u8>().cast_const();
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), n);
            }
            len = n;
        }
    });
    if len == 0 {
        return None;
    }
    std::str::from_utf8(&out[..len])
        .ok()
        .filter(|s| !s.is_empty())
}

/// Fixed-capacity stack writer that silently truncates on UTF-8 boundaries.
struct StackBuf {
    buf: [u8; MAX_LEN],
    used: usize,
}

impl StackBuf {
    const fn new() -> Self {
        Self {
            buf: [0u8; MAX_LEN],
            used: 0,
        }
    }
}

impl fmt::Write for StackBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let rem = MAX_LEN.saturating_sub(self.used);
        if rem == 0 {
            return Ok(());
        }
        let take = if s.len() <= rem {
            s.len()
        } else {
            let mut end = rem;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            end
        };
        if take > 0 {
            self.buf[self.used..self.used + take].copy_from_slice(&s.as_bytes()[..take]);
            self.used += take;
        }
        Ok(())
    }
}

/// RAII guard that sets the current thread's crash context and restores the
/// previous context on drop (including during stack unwinding).
pub struct ContextGuard {
    prev: [u8; MAX_LEN],
    prev_len: usize,
    _not_send: PhantomData<*mut ()>,
}

impl ContextGuard {
    /// Enter a crash context scope with a plain string slice.
    pub fn enter(text: &str) -> Self {
        let (prev, prev_len) = swap_slot(clamp_utf8(text));
        Self {
            prev,
            prev_len,
            _not_send: PhantomData,
        }
    }

    /// Enter a crash context scope formatted directly into a stack buffer
    /// (zero heap allocation).
    pub fn enter_fmt(args: fmt::Arguments<'_>) -> Self {
        let mut stack = StackBuf::new();
        let _ = fmt::write(&mut stack, args);
        let (prev, prev_len) = swap_slot(&stack.buf[..stack.used]);
        Self {
            prev,
            prev_len,
            _not_send: PhantomData,
        }
    }
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        let _ = swap_slot(&self.prev[..self.prev_len]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_guard_sets_nests_and_clears() {
        let mut buf = [0u8; MAX_LEN];
        assert_eq!(current(&mut buf), None);
        {
            let _outer = ContextGuard::enter("compiling compute pipeline deadbeef");
            assert_eq!(
                current(&mut buf),
                Some("compiling compute pipeline deadbeef")
            );
            {
                let _inner = ContextGuard::enter_fmt(format_args!(
                    "compiling graphics pipeline [vertex {:016x}]",
                    0x0123_4567_89ab_cdefu64
                ));
                assert_eq!(
                    current(&mut buf),
                    Some("compiling graphics pipeline [vertex 0123456789abcdef]")
                );
            }
            assert_eq!(
                current(&mut buf),
                Some("compiling compute pipeline deadbeef")
            );
        }
        assert_eq!(current(&mut buf), None);
    }

    #[test]
    fn context_guard_clears_on_unwind() {
        let mut buf = [0u8; MAX_LEN];
        let _outer = ContextGuard::enter("outer context");
        let panicked = std::panic::catch_unwind(|| {
            let _inner = ContextGuard::enter("inner panicking context");
            let mut inner_buf = [0u8; MAX_LEN];
            assert_eq!(current(&mut inner_buf), Some("inner panicking context"));
            panic!("simulated failure");
        });
        assert_eq!(panicked.is_err(), true);
        assert_eq!(current(&mut buf), Some("outer context"));
        drop(_outer);
        assert_eq!(current(&mut buf), None);
    }

    #[test]
    fn context_guard_truncates_utf8_cleanly() {
        let mut buf = [0u8; MAX_LEN];
        let long = "é".repeat(MAX_LEN);
        {
            let _g = ContextGuard::enter(&long);
            let got = current(&mut buf).expect("non-empty");
            assert!(got.len() <= MAX_LEN);
            assert!(got.chars().all(|c| c == 'é'));
        }
        assert_eq!(current(&mut buf), None);

        let long_fmt = "x".repeat(MAX_LEN + 32);
        {
            let _g = ContextGuard::enter_fmt(format_args!("prefix:{long_fmt}"));
            let got = current(&mut buf).expect("non-empty");
            assert_eq!(got.len(), MAX_LEN);
            assert!(got.starts_with("prefix:"));
        }
        assert_eq!(current(&mut buf), None);
    }
}
