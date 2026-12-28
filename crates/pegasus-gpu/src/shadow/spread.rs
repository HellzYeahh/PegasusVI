//! Memory-bound work spread over a few kept threads: the snapshots of
//! ranges shaders may write, taken together once a submission's refreshes
//! are done, and the search for what the shaders changed once it has run.
//!
//! One run had 7,000 declared ranges a frame, all small, and spent 51 ms
//! snapshotting and 35 ms comparing them on the submitting thread alone,
//! bound by one core's memory bandwidth. Cutting the work into pieces of
//! about 1 MiB and running them on a handful of threads plus the caller
//! removes that wall. The bytes snapshotted and the bytes compared are the
//! same: a declared range is left alone by every refresh until it is merged.
//!
//! Each call publishes one batch. Threads (the kept ones and any caller
//! waiting for its own batch) always take from the oldest batch that still
//! has unclaimed jobs, so no call is starved by later ones. Jobs are handed
//! out under the line's lock and run with it let go.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::spans::PIECE;

pub(super) type Job = Box<dyn FnOnce() + Send>;

/// About this many bytes of copying or comparing per job.
pub(super) const WIDE_JOB: usize = 1 << 20;

/// What one call is waiting on: lock-free remaining-job counter paired with a
/// completion flag and condvar touched only when the final job finishes.
struct Lot {
    call: u64,
    unfinished: AtomicUsize,
    done: Mutex<bool>,
    finished: Condvar,
}

impl Lot {
    fn run(&self, job: Job) {
        job();
        if self.unfinished.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            self.finished.notify_all();
        }
    }
}

/// One call's jobs not handed out yet. They live in the line itself, so a
/// claim is a plain step of the iterator under the line's lock: no atomic
/// counter or per-job lock for the kept threads to fight over.
struct Waiting {
    lot: Arc<Lot>,
    jobs: std::vec::IntoIter<Job>,
}

/// The kept threads' line of batches.
struct Crew {
    line: Mutex<VecDeque<Waiting>>,
    wake: Condvar,
}

impl Crew {
    /// The oldest batch with an unclaimed job, and that job; a batch leaves
    /// the line with its last job. Called with the line locked.
    fn next(line: &mut VecDeque<Waiting>) -> Option<(Arc<Lot>, Job)> {
        loop {
            let front = line.front_mut()?;
            let Some(job) = front.jobs.next() else {
                line.pop_front();
                continue;
            };
            if front.jobs.len() > 0 {
                return Some((front.lot.clone(), job));
            }
            // Its last job: the batch's own handle goes with it.
            let drained = line.pop_front()?;
            return Some((drained.lot, job));
        }
    }
}

thread_local! {
    /// Calls from this thread are counted as the landing side's ([`mark_landing_thread`]).
    static BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the calling thread as the one that lands flights: its calls are
/// counted apart in [`SPREAD_STATS`].
pub(crate) fn mark_landing_thread() {
    BEHIND.with(|flag| flag.set(true))
}

/// Since the last frame-rate line, of calls with more than one job: from
/// the submitting side, calls, wall microseconds, microseconds waiting for
/// the kept threads after the caller ran out of jobs; the same three from
/// the landing side; jobs of another call that a caller ran.
pub(super) static SPREAD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Reads and clears [`SPREAD_STATS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn spread_counts() -> [u64; 7] {
    SPREAD_STATS
        .each_ref()
        .map(|slot| slot.swap(0, Ordering::Relaxed))
}

static CREW: OnceLock<Crew> = OnceLock::new();

fn crew() -> &'static Crew {
    static HIRED: std::sync::Once = std::sync::Once::new();
    let crew = CREW.get_or_init(|| Crew {
        line: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    });
    HIRED.call_once(|| {
        // A quarter of the hardware threads, between 2 and 6.
        let cores = std::thread::available_parallelism().map_or(16, |n| n.get());
        let hands = (cores / 4).clamp(2, 6);
        for index in 0..hands {
            let spawned = std::thread::Builder::new()
                .name(format!("pegasus-wide-{index}"))
                .spawn(work_loop);
            if let Err(error) = spawned {
                tracing::warn!(%error, "a thread for spreading copies could not start");
            }
        }
    });
    crew
}

fn work_loop() {
    crate::host::mark_frame_thread();
    let crew = CREW
        .get()
        .expect("the crew exists before its threads start");
    loop {
        let (batch, job) = {
            let mut line = crew.line.lock().unwrap_or_else(|e| e.into_inner());
            let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
            loop {
                if let Some(next) = Crew::next(&mut line) {
                    break next;
                }
                line = crew.wake.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let _zone = pegasus_tracy::zone!("spread job");
        batch.run(job);
    }
}

/// Runs `jobs` on the kept threads and on this one; returns once every job
/// has finished. The jobs copy and compare memory and do not panic.
pub(super) fn wide(jobs: Vec<Job>) {
    let _zone = pegasus_tracy::zone!("spread over the crew");
    if jobs.len() <= 1 {
        jobs.into_iter().for_each(|job| job());
        return;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let began = std::time::Instant::now();
    let behind = BEHIND.with(|flag| flag.get());
    let mine = Arc::new(Lot {
        call: CALLS.fetch_add(1, Ordering::Relaxed),
        unfinished: AtomicUsize::new(jobs.len()),
        done: Mutex::new(false),
        finished: Condvar::new(),
    });
    let crew = crew();
    crew.line
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(Waiting {
            lot: mine.clone(),
            jobs: jobs.into_iter(),
        });
    crew.wake.notify_all();
    // Help with whatever is oldest until the line is empty. The line's lock
    // is let go before the job runs: the kept threads and any other caller
    // must be able to claim jobs meanwhile.
    loop {
        let claimed = {
            let mut line = crew.line.lock().unwrap_or_else(|e| e.into_inner());
            Crew::next(&mut line)
        };
        let Some((batch, job)) = claimed else {
            break;
        };
        if batch.call != mine.call {
            SPREAD_STATS[6].fetch_add(1, Ordering::Relaxed);
        }
        let _zone = pegasus_tracy::zone!("spread job");
        batch.run(job);
    }
    let helped = began.elapsed();
    if mine.unfinished.load(Ordering::Acquire) > 0 {
        let mut done = mine.done.lock().unwrap_or_else(|e| e.into_inner());
        let _waiting = crate::stall::doing(
            crate::stall::Doing::WideWait,
            mine.unfinished.load(Ordering::Relaxed) as u64,
        );
        while !*done {
            done = mine.finished.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
    let total = began.elapsed();
    let side = if behind { 3 } else { 0 };
    SPREAD_STATS[side].fetch_add(1, Ordering::Relaxed);
    SPREAD_STATS[side + 1].fetch_add(total.as_micros() as u64, Ordering::Relaxed);
    SPREAD_STATS[side + 2].fetch_add(
        total.saturating_sub(helped).as_micros() as u64,
        Ordering::Relaxed,
    );
}

/// [`wide`] for the host's own work on copies (a submission's refreshes,
/// the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Bundles `jobs` built by `make` from items of about `weight` bytes into
/// jobs of about [`WIDE_JOB`] bytes, and runs them.
struct Packer<T> {
    jobs: Vec<Job>,
    current: Vec<T>,
    weight: usize,
}

impl<T: Send + 'static> Packer<T> {
    fn new() -> Self {
        Self {
            jobs: Vec::new(),
            current: Vec::new(),
            weight: 0,
        }
    }

    /// Room left in the current job.
    fn room(&self) -> usize {
        WIDE_JOB - self.weight
    }

    /// Adds `item` of `bytes`; closes the job once it is full.
    fn add(&mut self, item: T, bytes: usize, make: &impl Fn(Vec<T>) -> Job) {
        self.current.push(item);
        self.weight += bytes;
        if self.weight >= WIDE_JOB {
            self.close(make);
        }
    }

    fn close(&mut self, make: &impl Fn(Vec<T>) -> Job) {
        self.weight = 0;
        if !self.current.is_empty() {
            self.jobs.push(make(std::mem::take(&mut self.current)));
        }
    }

    fn finish(mut self, make: &impl Fn(Vec<T>) -> Job) -> Vec<Job> {
        self.close(make);
        self.jobs
    }
}

/// Memory copies `(source, destination, bytes)` as jobs of about
/// [`WIDE_JOB`] bytes: long copies are split, short ones bundled.
pub(super) fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let make = |bundle: Vec<(usize, usize, usize)>| -> Job {
        Box::new(move || {
            for (src, dst, n) in bundle {
                // SAFETY: the caller's ranges: a copy's mapping and its
                // snapshot, which never overlap and outlive the job.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
            }
        })
    };
    let mut packer = Packer::new();
    for (src, dst, n) in copies {
        let mut done = 0;
        while done < n {
            let step = packer.room().min(n - done);
            packer.add((src + done, dst + done, step), step, &make);
            done += step;
        }
    }
    packer.finish(&make)
}

/// One compare to run: where the copy's bytes are, where its snapshot's
/// are, the title address the copy begins at, and the offsets to compare.
/// An all-zero scan compares nothing.
pub(super) type Scan = (usize, usize, usize, usize, usize);

/// For each scan, the 64 KiB pieces (aligned to title memory) of its range
/// whose bytes differ from the snapshot, as ascending `(offset, bytes)`.
/// Runs on several threads; every job holds whole pieces only.
pub(super) fn find_pieces(scans: Vec<Scan>) -> Vec<Vec<(usize, usize)>> {
    // A job's share of one scan: the scan, the offsets, which scan it is and
    // its order among that scan's shares.
    type Share = (Scan, usize, usize);
    let results: Arc<Mutex<Vec<(usize, usize, Vec<(usize, usize)>)>>> = Arc::default();
    let sink = results.clone();
    let make = move |shares: Vec<Share>| -> Job {
        let sink = sink.clone();
        Box::new(move || {
            let mut out = Vec::with_capacity(shares.len());
            for ((data, snapshot, start, lo, hi), which, order) in shares {
                let mut differing = Vec::new();
                let mut at = lo;
                while at < hi {
                    let n = (PIECE - (start + at) % PIECE).min(hi - at);
                    // SAFETY: inside the copy's mapping and its snapshot,
                    // neither of which is written while results are compared.
                    let (now, then) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((snapshot + at) as *const u8, n),
                        )
                    };
                    if now != then {
                        differing.push((at, n));
                    }
                    at += n;
                }
                out.push((which, order, differing));
            }
            sink.lock().unwrap_or_else(|e| e.into_inner()).extend(out);
        })
    };
    let count = scans.len();
    let mut packer: Packer<Share> = Packer::new();
    for (which, scan) in scans.into_iter().enumerate() {
        let (_, _, start, lo, hi) = scan;
        let mut at = lo;
        for order in 0.. {
            if at >= hi {
                break;
            }
            // Cut on a piece line so no piece is split between jobs.
            let mut cut = (at + packer.room().max(PIECE)).min(hi);
            if cut < hi {
                cut -= (start + cut) % PIECE;
                if cut <= at {
                    cut = (at + PIECE - (start + at) % PIECE).min(hi);
                }
            }
            packer.add(
                ((scan.0, scan.1, start, at, cut), which, order),
                cut - at,
                &make,
            );
            at = cut;
        }
    }
    wide(packer.finish(&make));
    let mut found = std::mem::take(&mut *results.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|&(which, order, _)| (which, order));
    let mut per_scan = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        per_scan[which].extend(pieces);
    }
    per_scan
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::{Duration, Instant};

    const PATIENCE: Duration = Duration::from_secs(5);

    /// Two jobs of one call that each wait for the other to have begun:
    /// whoever runs the first must leave the line open so that someone else
    /// can claim the second. The old code ran every job with the line's
    /// lock let go; holding it across a job would leave one of them waiting
    /// out its patience whenever the caller claims first.
    #[test]
    fn two_jobs_of_one_call_can_run_at_the_same_time() {
        for _ in 0..40 {
            let begun = Arc::new([AtomicBool::new(false), AtomicBool::new(false)]);
            let gave_up = Arc::new(AtomicBool::new(false));
            let jobs: Vec<Job> = (0..2)
                .map(|me| {
                    let begun = begun.clone();
                    let gave_up = gave_up.clone();
                    Box::new(move || {
                        begun[me].store(true, Ordering::SeqCst);
                        let since = Instant::now();
                        while !begun[1 - me].load(Ordering::SeqCst) {
                            if since.elapsed() > PATIENCE {
                                gave_up.store(true, Ordering::SeqCst);
                                return;
                            }
                            std::thread::yield_now();
                        }
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert!(
                !gave_up.load(Ordering::SeqCst),
                "a job waited in vain for the other job of its call to begin"
            );
        }
    }

    /// A job the calling thread runs itself finds the line's lock free (or
    /// free again soon: other calls take it briefly). Held across the job,
    /// the lock is the caller's own and can never be taken.
    #[test]
    fn the_caller_runs_its_jobs_with_the_line_let_go() {
        let caller = std::thread::current().id();
        let ran_here = Arc::new(AtomicUsize::new(0));
        let shut_out = Arc::new(AtomicUsize::new(0));
        for _ in 0..1000 {
            let jobs: Vec<Job> = (0..16)
                .map(|_| {
                    let ran_here = ran_here.clone();
                    let shut_out = shut_out.clone();
                    Box::new(move || {
                        std::thread::sleep(Duration::from_micros(200));
                        if std::thread::current().id() != caller {
                            return;
                        }
                        ran_here.fetch_add(1, Ordering::SeqCst);
                        let since = Instant::now();
                        while crew().line.try_lock().is_err() {
                            if since.elapsed() > PATIENCE {
                                shut_out.fetch_add(1, Ordering::SeqCst);
                                return;
                            }
                            std::thread::yield_now();
                        }
                    }) as Job
                })
                .collect();
            wide(jobs);
            if ran_here.load(Ordering::SeqCst) > 0 {
                break;
            }
        }
        assert!(
            ran_here.load(Ordering::SeqCst) > 0,
            "the caller never ran a job of its own"
        );
        assert_eq!(
            shut_out.load(Ordering::SeqCst),
            0,
            "a job ran with the line locked"
        );
    }

    #[test]
    fn lot_atomic_completion_handles_fast_and_wait_paths() {
        for batch_size in [2usize, 4, 8, 24] {
            for round in 0..64 {
                let completed = Arc::new(AtomicUsize::new(0));
                let jobs: Vec<Job> = (0..batch_size)
                    .map(|idx| {
                        let completed = completed.clone();
                        Box::new(move || {
                            if round % 4 == 0 && idx == 0 {
                                std::thread::yield_now();
                            }
                            completed.fetch_add(1, Ordering::Relaxed);
                        }) as Job
                    })
                    .collect();
                wide(jobs);
                assert_eq!(
                    completed.load(Ordering::Acquire),
                    batch_size,
                    "batch_size={batch_size}, round={round}"
                );
            }
        }
    }
}
