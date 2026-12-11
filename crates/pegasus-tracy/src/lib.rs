//! Thin profiler instrumentation facade for PegasusVI (optional Tracy backend).
//!
//! Dispatches cleanly between the live `tracy_client` backend when compiled with
//! `--features tracy` and a zero-cost compile-time stub backend otherwise.

#[cfg(all(feature = "tracy"))]
#[path = "backend_live.rs"]
mod backend;

#[cfg(not(all(feature = "tracy")))]
#[path = "backend_stub.rs"]
mod backend;

#[cfg(all(feature = "tracy"))]
#[doc(hidden, alias = "tracy_client")]
pub use backend::client_api as __client;

#[cfg(all(feature = "tracy"))]
#[doc(hidden, alias = "emit_message")]
pub use backend::emit_timeline_msg as __emit_message;

/// True when this crate was compiled with the `tracy` feature enabled.
pub const ON: bool = cfg!(all(feature = "tracy"));

pub use backend::{
    GpuTimelineRow as CardRow, ProfilerZone as Zone, SpanLoc as Location,
    await_client as wait_for_profiler, fine_zones_enabled as fine, is_connected as connected,
    mark_primary_frame as frame_mark, set_current_thread_name as thread_name,
    set_guest_thread_name as title_thread_name,
};

/// Consumes `format_args!` in disabled builds solely for compile-time validation.
#[doc(hidden, alias = "typecheck_args")]
#[inline]
pub fn __typecheck_args(_: std::fmt::Arguments<'_>) {}

/// Fixed-capacity UTF-8 stack formatter that never allocates or splits multi-byte codepoints.
#[cfg(any(all(feature = "tracy"), test))]
pub(crate) struct InlineUtf8Buf<const N: usize> {
    storage: [u8; N],
    used: usize,
}

#[cfg(any(all(feature = "tracy"), test))]
impl<const N: usize> InlineUtf8Buf<N> {
    pub(crate) const fn new() -> Self {
        Self {
            storage: [0u8; N],
            used: 0,
        }
    }

    pub(crate) fn as_slice(&self) -> &str {
        std::str::from_utf8(&self.storage[..self.used]).unwrap_or_default()
    }
}

#[cfg(any(all(feature = "tracy"), test))]
impl<const N: usize> std::fmt::Write for InlineUtf8Buf<N> {
    fn write_str(&mut self, fragment: &str) -> std::fmt::Result {
        let avail = N.saturating_sub(self.used);
        if avail == 0 {
            return Ok(());
        }
        let mut copy_len = fragment.len().min(avail);
        while copy_len > 0 && !fragment.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        self.storage[self.used..self.used + copy_len]
            .copy_from_slice(&fragment.as_bytes()[..copy_len]);
        self.used += copy_len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    #[test]
    fn inline_utf8_buf_truncates_on_scalar_boundary() {
        let mut buf = InlineUtf8Buf::<7>::new();
        write!(&mut buf, "€€€").unwrap();
        assert_eq!(buf.as_slice(), "€€");
        assert_eq!(buf.as_slice().len(), 6);
    }

    #[test]
    fn zone_and_macros_compile_and_behave_without_profiler() {
        let z = zone!("unit-test", "frame {}", 42u32);
        assert_eq!(z.on(), connected());
        z.value(99);
        let zf = zone_fine!("unit-fine");
        assert!(!zf.on() || fine());
        plot!("unit-plot", 12.5f32);
        message!("unit-msg {}", "ok");
        frame_mark();
        frame_mark_named!("unit-secondary");
        thread_name("unit-thread");
        title_thread_name("unit-title-thread");
    }
}
