//! PegasusVI shadow-refresh provenance telemetry (`PEGASUS_ASK_WHY=1`).
//!
//! Tags every host-copy refresh request with its caller category and declared
//! byte span. Outside `feature = "diagnostics"`, [`Ask`] compiles to a
//! zero-sized marker type so production builds pay zero memory or CPU overhead.
//!
//! In diagnostics builds a *unit* is one `Shadow::update` or
//! `Shadow::take_exact` call from the submission's batch, with the refresh
//! steps it merged as its members (`unit`). The bytes it asked the write
//! watch about are split by the members' declared sizes and by what the
//! title's events say of them (`classes`), counted per (reservation, asker),
//! per reservation and per host copy (`tables`), and logged with the frame
//! lines (`lines`).

#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))] // release builds keep zero-sized Ask

/// Subsystem origin that requested a shadow-buffer refresh.
#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum RefreshOrigin {
    RootSrvSized = 0,
    RootSrv = 1,
    RootCbv = 2,
    RootUav = 3,
    Vertex = 4,
    Index = 5,
    TableSrv = 6,
    TableUav = 7,
    TableCbv = 8,
    TableOther = 9,
    HeapViews = 10,
    Indirect = 11,
    CopySource = 12,
    CopyDest = 13,
    Fill = 14,
    RtRange = 15,
    RtWhole = 16,
}
pub(crate) use RefreshOrigin as Who;

#[cfg(feature = "diagnostics")]
const ORIGIN_NAMES: [&str; 17] = [
    "root-srv(sized)",
    "root-srv(unsized)",
    "root-cbv",
    "root-uav",
    "vertex-buf",
    "index-buf",
    "table-srv",
    "table-uav",
    "table-cbv",
    "table-other",
    "heap-views",
    "indirect-args",
    "copy-src",
    "copy-dst",
    "fill-or-upload",
    "rt-builder",
    "rt-whole",
];

/// Caller tag attached to each shadow refresh request (zero-sized in release builds).
#[derive(Clone, Copy)]
pub(crate) struct RefreshTag {
    #[cfg(feature = "diagnostics")]
    origin: RefreshOrigin,
    #[cfg(feature = "diagnostics")]
    declared_bytes: u64,
}
pub(crate) use RefreshTag as Ask;

impl RefreshTag {
    #[cfg(feature = "diagnostics")]
    #[inline]
    pub(crate) fn new(origin: RefreshOrigin, declared: Option<u64>) -> Self {
        Self {
            origin,
            declared_bytes: declared.unwrap_or(u64::MAX),
        }
    }

    #[cfg(not(feature = "diagnostics"))]
    #[inline]
    pub(crate) fn new(origin: RefreshOrigin, declared: Option<u64>) -> Self {
        let _ = (origin, declared);
        Self {}
    }

    #[inline]
    pub(crate) fn sized(origin: RefreshOrigin, bytes: u64) -> Self {
        Self::new(origin, Some(bytes))
    }

    #[inline]
    pub(crate) fn sizeless(origin: RefreshOrigin) -> Self {
        Self::new(origin, None)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn asker_name(&self) -> &'static str {
        ORIGIN_NAMES[self.origin as usize]
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn who(&self) -> RefreshOrigin {
        self.origin
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn declared_size(&self) -> Option<u64> {
        (self.declared_bytes != u64::MAX).then_some(self.declared_bytes)
    }
}

#[cfg(feature = "diagnostics")]
mod classes;
#[cfg(feature = "diagnostics")]
mod lines;
#[cfg(feature = "diagnostics")]
mod spans;
#[cfg(feature = "diagnostics")]
mod tables;
#[cfg(feature = "diagnostics")]
mod unit;

#[cfg(feature = "diagnostics")]
pub(crate) use lines::report;
#[cfg(feature = "diagnostics")]
pub(crate) use unit::{UnitPath, asked, busy, finals, on, said, unit_closes, unit_opens, whole};
