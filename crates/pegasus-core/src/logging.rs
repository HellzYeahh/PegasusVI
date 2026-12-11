//! Unified `tracing` subscriber setup for PegasusVI binaries.
//!
//! Reads `PEGASUS_LOG` (falling back to `RUST_LOG`). Standard release builds
//! cap output at `INFO`, while builds enabling the `diagnostics` Cargo feature
//! unlock `DEBUG`/`TRACE` and default PegasusVI crate targets to `debug`.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Maximum log verbosity permitted by the active Cargo feature profile.
const MAX_LEVEL: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// Fallback `EnvFilter` directive applied when neither `PEGASUS_LOG` nor `RUST_LOG` is set.
const DEFAULT_DIRECTIVES: &str = if cfg!(feature = "diagnostics") {
    "info,pegasus=debug"
} else {
    "info,pegasus=info"
};

/// Installs the global stderr `tracing` subscriber (idempotent on repeat calls).
pub fn init_subscriber() {
    let env_filter = crate::env::var("PEGASUS_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|spec| EnvFilter::try_new(spec).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT_DIRECTIVES));

    let _ = tracing_subscriber::registry()
        .with(MAX_LEVEL)
        .with(env_filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .try_init();
}

pub use init_subscriber as init;
