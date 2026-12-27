//! Shared plumbing for PegasusVI crates and CLI tools.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`env`]: `PEGASUS_*` environment variable helpers.
//! * [`policy`]: runtime guard keeping game-derived data outside the source tree.
//! * [`logging`]: unified tracing setup for all binaries.

pub mod config;
pub mod crash_context;
pub mod env;
pub mod env_switch;
pub mod i18n;
pub mod inquisitor;
pub mod logging;
pub mod pad;
pub mod policy;
pub mod retired_shaders;
pub mod sim;
pub mod topology;
pub mod warp_input;

pub use config::{Config, runtime_bin_dir, runtime_exe_path};
pub use env_switch as switch;
pub use policy::{PolicyError, ensure_outside_repo};

/// User-facing release version string shared by the CLI, settings menu, and performance HUD.
/// Kept distinct from workspace `CARGO_PKG_VERSION` (`0.1.0`) so on-disk shader caches remain warm.
pub const VERSION: &str = "3.5.0";
