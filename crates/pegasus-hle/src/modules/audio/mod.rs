//! Xbox Audio Coprocessor HAL (`acphal.dll`): APU device-addressable heap,
//! SHAPE context arrays, command/message ring interface, and background XMA2
//! hardware-context decoding engine.
//!
//! Titles allocate audio slabs from the APU heap (receiving 32-bit device
//! addresses alongside host pointers), request SHAPE context arrays, and issue
//! commands through the COM-style `IAcpHal` vtable. Enabled XMA2 contexts are
//! serviced round-robin on a hardened real-time worker thread that decodes into
//! each context's 256-byte-block PCM output ring while mixer `ADVANCE_XMA_READ`
//! commands run concurrently via a lock-split register synchronization protocol.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod acp;
mod arena;
mod xma_engine;

#[cfg(test)]
mod tests;

#[cfg(feature = "diagnostics")]
use std::sync::OnceLock;
use std::sync::{Mutex, MutexGuard};
#[cfg(feature = "diagnostics")]
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

pub use acp::{Acp, AcpHalCreate};
pub use arena::{
    ApuAlloc, ApuCreateHeap, ApuFree, ApuHeapGetState, ApuHeapState, ApuIsVirtualAddressValid,
    ApuMapApuAddress, ApuMapVirtualAddress,
};
pub use xma_engine::{AcpHalAllocateShapeContexts, AcpHalReleaseShapeContexts, ShapeContexts};

const HR_E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const HR_E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn acquire_unpoisoned<T>(mu: &Mutex<T>) -> MutexGuard<'_, T> {
    mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Spawns a 1 Hz trace probe measuring Windows `Sleep(1)` wake precision when
/// trace logging is enabled (differentiates 1 ms timer resolution from 15.6 ms).
#[cfg(feature = "diagnostics")]
pub fn sleep_granularity_probe() {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("pegasus-timer-probe".into())
        .spawn(|| {
            use windows_sys::Win32::System::Threading;
            let cadence = Duration::from_millis(1000);
            loop {
                std::thread::sleep(cadence);
                let before = Instant::now();
                // SAFETY: Win32 sleep for 1 ms.
                unsafe { Threading::Sleep(1) };
                let elapsed_ms = before.elapsed().as_secs_f32() * 1000.0;
                tracing::trace!(elapsed_ms, "audio: host Sleep(1) granularity sample");
            }
        });
}

/// Returns the reporting interval in milliseconds configured via
/// `PEGASUS_VOICE_LOG=<ms>`, shared with the `xapu.dll` Opus stream logger.
#[cfg(feature = "diagnostics")]
pub(crate) fn voice_log_interval_ms() -> Option<u128> {
    static INTERVAL: OnceLock<Option<u128>> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_VOICE_LOG")
            .ok()
            .and_then(|raw| raw.trim().parse::<u128>().ok())
            .filter(|&ms| ms > 0)
    })
}

pub(crate) fn module() -> HleModule {
    let exports = vec![
        hle_export!(AcpHalCreate),
        hle_export!(AcpHalAllocateShapeContexts),
        hle_export!(AcpHalReleaseShapeContexts),
        hle_export!(ApuCreateHeap),
        hle_export!(ApuAlloc),
        hle_export!(ApuFree),
        hle_export!(ApuMapVirtualAddress),
        hle_export!(ApuMapApuAddress),
        hle_export!(ApuIsVirtualAddressValid),
        hle_export!(ApuHeapGetState),
    ];
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports,
    }
}
