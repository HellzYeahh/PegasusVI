//! The compile threads: started on first use, each taking pipelines from
//! the lanes and building them in parallel. The driver compiles on the
//! calling thread, so one compile occupies a thread for its whole length.

use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::boost::{self, GATES, Gate};
use super::{TALLY, lanes, progress, settings};

/// Whether compile threads run; starts them the first time it is asked.
pub(super) fn running() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(start_all)
}

fn start_all() -> bool {
    let (steady, held) = settings::thread_counts();
    let stack = settings::compile_stack_bytes();
    let mut any = false;
    for index in 0..held {
        let mut builder = std::thread::Builder::new().name(format!("pegasus-pipelines-{index}"));
        if let Some(bytes) = stack {
            builder = builder.stack_size(bytes);
        }
        match builder.spawn(move || serve(index, steady)) {
            Ok(_) => {
                TALLY.threads.fetch_add(1, Ordering::Relaxed);
                any = true;
            }
            Err(error) => tracing::warn!(%error, "pipeline compile threads: one did not start"),
        }
    }
    any
}

fn nanos(span: Duration) -> u64 {
    u64::try_from(span.as_nanos()).unwrap_or(u64::MAX)
}

/// One compile thread's loop.
fn serve(index: usize, steady: usize) {
    boost::publish_current_thread(index);
    // Threads past the raisable ones get a gate of their own that no waiter
    // ever sees.
    let own = Gate::new();
    let gate = GATES.get(index).unwrap_or(&own);
    // The priority this thread believes it has; `None` until first set or
    // after a waiter raised it.
    let mut known: Option<bool> = None;
    loop {
        if settings::retires(index, steady, progress::holding()) {
            TALLY.threads.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        let idle_from = Instant::now();
        let p = lanes::next_for(index);
        // Asked for before this thread took it: a waiter may have found no
        // builder to raise, and its next wake may only come with the build.
        if gate.raise_on_take(&p, || boost::set_current_priority(true)) {
            TALLY.raises.fetch_add(1, Ordering::Relaxed);
        }
        // Below the title's own threads, except during the menu hold when
        // asked for; never over a waiter's raise.
        let want =
            settings::wants_normal_priority(progress::holding(), settings::hold_priority_raised());
        known = gate.choose(known, want, |normal| {
            boost::set_current_priority(normal);
        });
        let build_from = Instant::now();
        let kind_slot = usize::from(p.is_compute());
        TALLY.busy.fetch_add(1, Ordering::Relaxed);
        TALLY.making_by_kind[kind_slot].fetch_add(1, Ordering::Relaxed);
        {
            // Clears the tag however the build ends, so no waiter raises a
            // thread that has moved on.
            let _building = boost::Building::new(&p.builder, boost::tag_of(index));
            p.build();
        }
        TALLY.making_by_kind[kind_slot].fetch_sub(1, Ordering::Relaxed);
        TALLY.busy.fetch_sub(1, Ordering::Relaxed);
        if p.released_warm.load(Ordering::Relaxed) && !p.is_driver_warmed() {
            super::predict::remember(&p);
        }
        // Only the thread lowers itself again, before its next pipeline.
        known = gate.settle(known);
        TALLY
            .idle_ns
            .fetch_add(nanos(build_from - idle_from), Ordering::Relaxed);
        TALLY
            .build_ns
            .fetch_add(nanos(build_from.elapsed()), Ordering::Relaxed);
        progress::one_done(p.is_compute());
    }
}
