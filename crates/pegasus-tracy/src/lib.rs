//! Zero-overhead profiling facade for PegasusVI with an optional Tracy backend.
//!
//! Compiles against [`backend_live`] when `--features tracy` is active and falls
//! back to a compile-time no-op [`backend_stub`] implementation otherwise.

#[cfg(feature = "tracy")]
#[path = "backend_live.rs"]
mod backend;

#[cfg(not(feature = "tracy"))]
#[path = "backend_stub.rs"]
mod backend;

/// Indicates whether this build includes live Tracy profiler instrumentation.
pub const ON: bool = cfg!(feature = "tracy");

#[cfg(feature = "tracy")]
#[doc(hidden, alias = "tracy_client")]
pub use backend::client_api as __client;

#[cfg(feature = "tracy")]
#[doc(hidden, alias = "emit_message")]
pub use backend::emit_timeline_msg as __emit_message;

pub use backend::{
    GpuTimelineRow as CardRow, ProfilerZone as Zone, SpanLoc as Location,
    await_client as wait_for_profiler, fine_zones_enabled as fine, is_connected as connected,
    mark_primary_frame as frame_mark, set_current_thread_name as thread_name,
    set_guest_thread_name as title_thread_name,
};

/// Accepts `format_args!` in disabled macro expansions so format strings remain type-checked.
#[doc(hidden, alias = "typecheck_args")]
#[inline]
pub fn __typecheck_args(_args: std::fmt::Arguments<'_>) {}

/// Stack-resident UTF-8 text accumulator that clips cleanly on scalar boundaries.
#[cfg(any(feature = "tracy", test))]
pub(crate) struct InlineUtf8Buf<const CAP: usize> {
    buf: [u8; CAP],
    len: usize,
}

#[cfg(any(feature = "tracy", test))]
impl<const CAP: usize> InlineUtf8Buf<CAP> {
    pub(crate) const fn new() -> Self {
        Self {
            buf: [0u8; CAP],
            len: 0,
        }
    }

    pub(crate) fn as_slice(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

#[cfg(any(feature = "tracy", test))]
impl<const CAP: usize> std::fmt::Write for InlineUtf8Buf<CAP> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let remaining = CAP.saturating_sub(self.len);
        if remaining == 0 {
            return Ok(());
        }
        let mut take = text.len().min(remaining);
        while take > 0 && !text.is_char_boundary(take) {
            take -= 1;
        }
        let end = self.len + take;
        self.buf[self.len..end].copy_from_slice(&text.as_bytes()[..take]);
        self.len = end;
        Ok(())
    }
}

#[cfg(test)]
mod tracy_facade_tests {
    use std::fmt::Write as _;

    use super::{InlineUtf8Buf, connected, fine, frame_mark, thread_name, title_thread_name};

    #[test]
    fn stack_utf8_buffer_respects_char_boundaries() {
        let mut out = InlineUtf8Buf::<7>::new();
        write!(&mut out, "€€€").expect("infallible write");
        assert_eq!(out.as_slice(), "€€");
        assert_eq!(out.as_slice().len(), 6);
    }

    #[test]
    fn macros_and_stub_controls_work_without_live_profiler() {
        let span = crate::zone!("nf2-unit", "iter {}", 7u32);
        assert_eq!(span.on(), connected());
        span.value(1234);
        let fine_span = crate::zone_fine!("nf2-fine");
        assert!(!fine_span.on() || fine());
        crate::plot!("nf2-plot", 3.5f32);
        crate::message!("nf2-msg {}", "ready");
        frame_mark();
        crate::frame_mark_named!("nf2-aux");
        thread_name("nf2-worker");
        title_thread_name("nf2-guest");
    }
}
