//! Zero-cost stub backend compiled when `--features tracy` is disabled.

use std::fmt::Arguments;

/// Always false when compiled without Tracy support.
#[inline]
pub fn is_connected() -> bool {
    false
}

/// No-op when compiled without Tracy support.
pub fn await_client() {}

/// Always false when compiled without Tracy support.
#[inline]
pub fn fine_zones_enabled() -> bool {
    false
}

/// Zero-sized placeholder span location descriptor.
pub struct SpanLoc;

/// Zero-sized no-op zone guard.
#[must_use = "profiler zone closes immediately if not bound"]
pub struct ProfilerZone;

impl ProfilerZone {
    /// Creates an inactive no-op zone.
    #[inline]
    pub fn off() -> Self {
        Self
    }

    /// No-op static location zone.
    #[inline]
    pub fn at(_loc: &'static SpanLoc) -> Self {
        Self
    }

    /// No-op dynamically named zone.
    #[inline]
    pub fn named(_label: &str) -> Self {
        Self
    }

    /// No-op fine-grained zone.
    #[inline]
    pub fn fine_at(_loc: &'static SpanLoc) -> Self {
        Self
    }

    /// Always false when compiled without Tracy support.
    #[inline]
    pub const fn on(&self) -> bool {
        false
    }

    /// No-op text attachment.
    #[inline]
    pub fn text(&self, _fmt_args: Arguments<'_>) {}

    /// No-op numeric value attachment.
    #[inline]
    pub fn value(&self, _numeric_tag: u64) {}
}

/// No-op primary frame marker.
#[inline]
pub fn mark_primary_frame() {}

/// No-op thread naming helper.
#[inline]
pub fn set_current_thread_name(_label: &str) {}

/// No-op guest thread naming helper.
#[inline]
pub fn set_guest_thread_name(_label: &str) {}

/// Zero-sized no-op GPU command-queue timeline row.
pub struct GpuTimelineRow;

impl GpuTimelineRow {
    /// Always returns `None` when compiled without Tracy support.
    pub fn new(_queue_label: &str, _now: i64, _tick_ns: f32) -> Option<Self> {
        None
    }

    /// No-op GPU clock sync.
    #[inline]
    pub fn sync(&self, _gpu_now: i64) {}

    /// No-op GPU zone start.
    #[inline]
    pub fn begin(&self, _label: &str, _timestamp: i64) {}

    /// No-op GPU zone end.
    #[inline]
    pub fn end(&self, _timestamp: i64) {}
}

/// Emits a `&'static Location` placeholder when Tracy is disabled.
#[macro_export]
macro_rules! location {
    ($label:literal) => {
        &$crate::Location
    };
}

/// Zero-cost [`zone!`] expansion that still type-checks format arguments.
#[macro_export]
macro_rules! zone { ($label:literal) => { $crate::Zone::off() }; ($label:literal, $($fmt:tt)+) => {{ if false { $crate::__typecheck_args(format_args!($($fmt)+)); } $crate::Zone::off() }}; }

/// Zero-cost [`zone_fine!`] expansion when Tracy is disabled.
#[macro_export]
macro_rules! zone_fine { ($($tokens:tt)+) => { $crate::zone!($($tokens)+) }; }

/// Zero-cost [`frame_mark_named!`] expansion when Tracy is disabled.
#[macro_export]
macro_rules! frame_mark_named {
    ($series:literal) => {};
}

/// Zero-cost [`plot!`] expansion that still type-checks `$sample`.
#[macro_export]
macro_rules! plot {
    ($series:literal, $sample:expr) => {
        if false {
            let _ = $sample;
        }
    };
}

/// Zero-cost [`message!`] expansion that still type-checks format arguments.
#[macro_export]
macro_rules! message { ($($fmt:tt)+) => { if false { $crate::__typecheck_args(format_args!($($fmt)+)); } }; }
