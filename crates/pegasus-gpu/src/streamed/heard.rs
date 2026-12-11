//! Test helper: what a piece of code logs, as text, so a frame line's
//! numbers can be checked. Only events on the calling thread are heard;
//! other tests running at the same time log elsewhere.

use std::sync::{Arc, Mutex};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// Keeps the message of every event it is given.
struct Ear(Arc<Mutex<Vec<String>>>);

struct Message<'a>(&'a mut String);

impl Visit for Message<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            *self.0 = format!("{value:?}");
        }
    }
}

impl Subscriber for Ear {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut text = String::new();
        event.record(&mut Message(&mut text));
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(text);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

/// The messages `run` logged on this thread, in order.
pub(crate) fn heard(run: impl FnOnce()) -> Vec<String> {
    let kept = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Ear(Arc::clone(&kept)), run);
    std::mem::take(&mut *kept.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The words of `line` that begin with a digit (numbers, hex addresses,
/// sizes such as `64x64x6`), in order.
#[cfg(feature = "diagnostics")]
pub(crate) fn numbers(line: &str) -> Vec<String> {
    line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.'))
        .map(|w| w.trim_end_matches('.'))
        .filter(|w| w.starts_with(|c: char| c.is_ascii_digit()))
        .map(String::from)
        .collect()
}

/// The numbers of `line` written with a decimal point (per-frame rates), as values.
#[cfg(feature = "diagnostics")]
pub(crate) fn rates(line: &str) -> Vec<f64> {
    numbers(line)
        .iter()
        .filter(|w| w.contains('.'))
        .filter_map(|w| w.parse().ok())
        .collect()
}
