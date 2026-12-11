//! The switch for timing lists one by one, in diagnostics builds only.
//!
//! With `PEGASUS_GPU_TIMING` set, the submission path runs every list of a
//! submission in an `ExecuteCommandLists` of its own and times it, and logs
//! the slow ones with their commands (the commands are known only while
//! `PEGASUS_D3D12_DRED` is on). Other modules read the switch as
//! `crate::host::timing_run`.

use std::sync::OnceLock;

/// Whether `PEGASUS_GPU_TIMING` is set. The environment is read on the
/// first call and the answer kept for the run.
pub(crate) fn timing() -> bool {
    static ASKED_FOR: OnceLock<bool> = OnceLock::new();
    *ASKED_FOR.get_or_init(|| pegasus_core::env::var_os("PEGASUS_GPU_TIMING").is_some())
}
