//! Shared plumbing for PegasusVI crates and CLI tools.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`env`]: `PEGASUS_*` environment variable helpers.
//! * [`policy`]: runtime guard keeping game-derived data outside the source tree.
//! * [`logging`]: unified tracing setup for all binaries.

pub mod config;
pub mod crash_context;
pub mod env;
pub mod i18n;
pub mod logging;
pub mod pad;
pub mod policy;
pub mod switch;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
