//! Standalone preparation. Build the same pending descriptions as a title
//! creation, without the title queue, watchdog, overlay or creation journal.
//! A prepared blob is addressable even on first launch with no created files:
//! Pending::host_pipeline -> HostPipeline::build -> blobs::pipeline uses the
//! descriptor key directly. The manifest is only an accelerator.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

pub use super::created::recipes::{BUILD_BLAKE3, Catalog};
use super::{Container, FourCC, Shader, blobs, make, make::Pending, manifest};

pub type Sources = HashMap<[u8; 32], Vec<u8>>;

/// Only for the dedicated --check process. Replaying graphics subobjects
/// calls resource::target_format, which otherwise probes the real adapter
/// for three optional formats. A CPU check describes the original formats.
/// Never let a check process build or publish adapter-dependent outputs.
pub fn disable_device_for_check() -> bool {
    crate::host::host_slot().set(None).is_ok()
}

/// Adapter-dependent target formats must be selected before reconstructing
/// the queue in the device path. Never called by --check.
pub fn open_device() -> Result<()> {
    crate::host::host().map(|_| ()).ok_or(Failure::NoDevice)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub phase: &'static str,
    pub done: usize,
    pub total: usize,
    pub failed: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Cancelled,
    NoDevice,
    Worker,
    Build,
    Excluded,
    Write,
}

type Result<T> = std::result::Result<T, Failure>;
type Poll<'a> = dyn FnMut(Progress) -> bool + 'a;

#[derive(Default)]
pub struct Plan {
    shaders: Vec<Arc<Shader>>,
    shader_names: HashSet<String>,
    queue: Vec<Arc<Pending>>,
    keys: HashSet<String>,
}

impl Plan {
    pub fn counts(&self) -> (usize, usize) {
        (self.shaders.len(), self.queue.len())
    }

    fn add_stage(&mut self, shader: &Arc<Shader>) {
        if self.shader_names.insert(shader.hash.clone()) {
            self.shaders.push(Arc::clone(shader));
        }
    }

    fn enqueue(&mut self, p: Arc<Pending>) {
        if self.keys.insert(p.run_key().to_owned()) {
            for stage in p.prepare_stages() {
                self.add_stage(stage);
            }
            self.queue.push(p);
        }
    }

    /// Resolve and validate each source independently, then union by the real
    /// pipeline key. A local hit may never hide missing portable inputs.
    pub fn include(
        &mut self,
        catalog: &Catalog,
        sources: &Sources,
        mut proceed: impl FnMut() -> bool,
    ) -> Result<bool> {
        let stats = catalog.stats();
        let mut cancelled = false;
        let mut seen = HashSet::new();
        let mut variants = 0;
        let report = catalog.replay(
            |hash| sources.get(hash),
            |pending| {
                if cancelled || !proceed() {
                    cancelled = true;
                    return;
                }
                let base = Arc::new(pending);
                if seen.insert(base.run_key().to_owned()) {
                    if catalog.quad_keys().contains(base.run_key()) {
                        variants += 1;
                        self.enqueue(Arc::new(Pending::quad_of(&base)));
                    }
                    self.enqueue(base);
                }
            },
        );
        if cancelled {
            return Err(Failure::Cancelled);
        }
        Ok(stats.records > 0
            && stats.shaders > 0
            && seen.len() == stats.records
            && report.submitted == stats.records
            && variants == stats.quads
            && report.missing_shader == 0
            && report.mismatched_shader == 0)
    }

    /// With no recipe, graphics state cannot be inferred. A single compute
    /// program needs only its container, as in create_compute.
    pub fn include_unlisted(&mut self, bytes: &[u8]) {
        let Ok(container) = Container::parse(bytes) else {
            return;
        };
        let Some(dxil) = container.part(FourCC::DXIL) else {
            return;
        };
        let Ok(programs) = pegasus_shader::native_programs(dxil.data) else {
            return;
        };
        let mut stages = programs
            .iter()
            .filter_map(|p| crate::shader_replace::stage_name(p.stage));
        let Some(stage) = stages.next() else { return };
        if stages.next().is_some() {
            return;
        }
        let shader = super::shader(stage, bytes);
        if stage == "compute" {
            let stages = vec![shader];
            if !super::is_bvh_builder_pipeline(&stages) {
                self.enqueue(Arc::new(Pending::new(stages, None)));
            }
        } else {
            self.add_stage(&shader);
        }
    }

    /// For explicit device verification only. Include two of each kind if
    /// present, with only their real stages. Never a substitute for a full run.
    pub fn smoke_sample(&self) -> Self {
        let mut selected = Self::default();
        let mut counts = HashMap::new();
        for p in &self.queue {
            let n = counts.entry(p.prepare_kind()).or_insert(0);
            if *n < 2 {
                selected.enqueue(Arc::clone(p));
                *n += 1;
            }
        }
        selected
    }

    /// Called once in the dedicated prepare process after configuring the same
    /// cache paths, console and overrides as Run. Never called by --check.
    pub fn build(&self, jobs: Option<usize>, poll: &mut Poll<'_>) -> Result<()> {
        if self.shaders.is_empty() {
            return Err(Failure::Build);
        }
        open_device()?;
        let folder = blobs::blob_folder().ok_or(Failure::Write)?;
        manifest::read_in();
        let mut excluded = HashMap::new();
        let queue: Vec<_> = self
            .queue
            .iter()
            .filter(|p| {
                if let Some(reason) = p.prepare_exclusion() {
                    *excluded.entry(reason).or_insert(0usize) += 1;
                    false
                } else {
                    true
                }
            })
            .collect();
        for (reason, count) in &excluded {
            eprintln!("Prepare omitted {count} pipelines by runtime policy ({reason})");
        }
        let (threads, stack) = make::prepare_threads();
        let pool = Pool {
            jobs: jobs.unwrap_or(threads).clamp(1, 64),
            stack,
        };
        let before = crate::shader_cache::counts();
        let shaders = pool.run("shaders", &self.shaders, poll, |sh| {
            let mut standalone = false;
            sh.translate_primary(&mut standalone)
                .map(|_| (Arc::clone(sh), standalone))
        })?;

        let built = pool.run("pipelines", &queue, poll, |p| p.prepare_blob());
        // Stop submitting first, even on cancel or a worker failure. Never
        // publish a manifest based on inflight data or a timed-out drain.
        let drained = drain(poll);
        let built = built?;
        drained?;
        eprintln!(
            "Prepare driver loaded={} compiled={}",
            blobs::LOADED.load(std::sync::atomic::Ordering::Relaxed),
            blobs::MADE.load(std::sync::atomic::Ordering::Relaxed)
        );
        if blobs::persistence_failed() {
            return Err(Failure::Write);
        }

        let entries: Vec<_> = shaders.iter().flatten().collect();
        let replacements = entries.iter().filter(|(_, standalone)| *standalone).count();
        let initial = crate::shader_cache::counts();
        eprintln!(
            "Prepare shaders hits={} misses={} standalone={replacements}",
            initial.0 - before.0,
            initial.1 - before.1
        );
        // A miss is not evidence of persistence: even a failed double decode
        // can return a valid in-memory translation. Demand one real cache hit
        // per consumed primary/baseline/quad entry on a second lookup.
        let total = entries.len() + built.len();
        let checked = pool.run(
            "flush",
            &entries,
            &mut |p| poll(Progress { total, ..p }),
            |(sh, standalone)| check_shader(sh, *standalone),
        )?;
        if !shader_writes_verified(&checked, initial, crate::shader_cache::counts()) {
            return Err(Failure::Write);
        }
        let verified = pool.run(
            "flush",
            &built,
            &mut |p| {
                poll(Progress {
                    done: entries.len() + p.done,
                    total,
                    ..p
                })
            },
            |key| {
                key.as_deref()
                    .filter(|k| blobs::persisted(folder, k))
                    .map(|_| ())
            },
        )?;
        let mut lost = false;
        for ((p, blob), valid) in queue.iter().zip(&built).zip(&verified) {
            if valid.is_some() {
                manifest::note(p.run_key(), blob.clone(), false);
            } else {
                lost |= blob.is_some();
                manifest::forget(p.run_key());
            }
        }
        manifest::write_out()
            .transpose()
            .map_err(|_| Failure::Write)?;
        if lost {
            Err(Failure::Write)
        } else if entries.len() != self.shaders.len()
            || self.queue.is_empty()
            || verified.iter().any(Option::is_none)
        {
            Err(Failure::Build)
        } else if !excluded.is_empty() {
            Err(Failure::Excluded)
        } else {
            Ok(())
        }
    }
}

fn shader_writes_verified(checked: &[Option<u64>], before: (u64, u64), after: (u64, u64)) -> bool {
    checked.iter().all(Option::is_some)
        && after.1 == before.1
        && after.0 == before.0 + checked.iter().flatten().sum::<u64>()
}

fn check_shader(shader: &Shader, standalone: bool) -> Option<u64> {
    use crate::shader_cache;
    let mut reads = 0;
    let twin = super::resolve_full_rt_twin(&shader.hash, shader.stage);
    let (hash, code) = match &twin {
        Some((name, program)) => (*name, program.console_code()),
        None => (shader.hash.as_str(), shader.console_code()),
    };
    if !standalone {
        if shader.primary_promoted(hash, twin.is_some()) {
            shader_cache::host_shader(code).ok()?;
        } else {
            shader_cache::host_shader_baseline(code).ok()?;
        }
        reads += 1;
    }
    if shader.baseline.get().is_some_and(Option::is_some) {
        shader_cache::host_shader_baseline(code).ok()?;
        reads += 1;
    }
    if shader.masked.get().is_some_and(Option::is_some) {
        shader_cache::host_shader_quad_masked(shader.console_code()).ok()?;
        reads += 1;
    }
    Some(reads)
}

const DRAIN_LIMIT: u64 = 0;
const BACKLOG_LIMIT: u64 = 256;

/// The control callback blocks while paused. Charge only the intervals
/// between callbacks, retaining the active wait accumulated before a pause.
#[derive(Default)]
struct WriterWait {
    previous_resume: Option<Instant>,
    active: Duration,
}

impl WriterWait {
    fn blocked(
        &mut self,
        pending: u64,
        limit: u64,
        before_poll: Instant,
        after_poll: Instant,
    ) -> Result<bool> {
        if pending <= limit {
            *self = Self::default();
            return Ok(false);
        }
        if let Some(previous) = self.previous_resume.replace(after_poll) {
            self.active += before_poll.saturating_duration_since(previous);
        }
        if self.active >= Duration::from_secs(30) {
            return Err(Failure::Write);
        }
        Ok(true)
    }
}

fn drain(poll: &mut Poll<'_>) -> Result<()> {
    let mut wait = WriterWait::default();
    let mut cancelled = false;
    while blobs::unwritten() != 0 {
        let before = Instant::now();
        if !cancelled {
            cancelled = !poll(Progress {
                phase: "flush",
                ..Progress::default()
            });
        }
        // The writer can finish while the coordinator is paused.
        if !wait.blocked(blobs::unwritten(), DRAIN_LIMIT, before, Instant::now())? {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    if cancelled {
        Err(Failure::Cancelled)
    } else {
        Ok(())
    }
}

// At most one item per worker. The coordinator alone reports progress,
// polls the controls and sends work. A pause stops dispatch immediately.
// Dropping the senders on any exit lets scoped threads finish and join.
struct Pool {
    jobs: usize,
    stack: Option<usize>,
}

impl Pool {
    fn run<T: Sync, U: Send>(
        &self,
        phase: &'static str,
        items: &[T],
        poll: &mut Poll<'_>,
        work: impl Fn(&T) -> Option<U> + Sync,
    ) -> Result<Vec<Option<U>>> {
        let mut progress = Progress {
            phase,
            total: items.len(),
            ..Progress::default()
        };
        let mut results: Vec<_> = (0..items.len()).map(|_| None).collect();
        thread::scope(|scope| {
            let (finished, events) = mpsc::channel();
            let mut senders = Vec::new();
            let mut free = Vec::new();
            for id in 0..self.jobs.min(items.len()) {
                let (tx, rx) = mpsc::channel::<usize>();
                let finished = finished.clone();
                let work = &work;
                let mut builder = thread::Builder::new().name(format!("prepare-{id}"));
                if let Some(bytes) = self.stack {
                    builder = builder.stack_size(bytes);
                }
                builder
                    .spawn_scoped(scope, move || {
                        for index in rx {
                            let answer =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    work(&items[index])
                                }));
                            if finished.send((id, index, answer)).is_err() {
                                break;
                            }
                        }
                    })
                    .map_err(|_| Failure::Worker)?;
                senders.push(tx);
                free.push(id);
            }
            drop(finished);
            let mut next = 0;
            let mut wait = WriterWait::default();
            loop {
                let before = Instant::now();
                if !poll(progress) {
                    return Err(Failure::Cancelled);
                }
                if progress.done == items.len() {
                    return Ok(results);
                }
                // A slow disk must not turn the async blob writer into an
                // unbounded second queue. Detect a stuck writer as well.
                if phase != "pipelines"
                    || !wait.blocked(blobs::unwritten(), BACKLOG_LIMIT, before, Instant::now())?
                {
                    while next < items.len()
                        && let Some(id) = free.pop()
                    {
                        senders[id].send(next).map_err(|_| Failure::Worker)?;
                        next += 1;
                    }
                }
                match events.recv_timeout(Duration::from_millis(100)) {
                    Ok((id, index, result)) => {
                        results[index] = result.map_err(|_| Failure::Worker)?;
                        progress.done += 1;
                        progress.failed += usize::from(results[index].is_none());
                        free.push(id);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => (),
                    Err(mpsc::RecvTimeoutError::Disconnected) => return Err(Failure::Worker),
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workers(jobs: usize) -> Pool {
        Pool { jobs, stack: None }
    }

    #[test]
    fn prepare_pause_excludes_control_time_from_drain_and_backpressure() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        for limit in [DRAIN_LIMIT, BACKLOG_LIMIT] {
            let mut wait = WriterWait::default();
            let pending = limit + 1;
            assert_eq!(wait.blocked(pending, limit, at(0), at(0)), Ok(true));
            // 29 active seconds, then two minutes paused. Only one active
            // second remains on the original deadline after resuming.
            assert_eq!(wait.blocked(pending, limit, at(29), at(149)), Ok(true));
            assert_eq!(
                wait.blocked(pending, limit, at(150), at(150)),
                Err(Failure::Write)
            );

            let mut wait = WriterWait::default();
            assert_eq!(wait.blocked(pending, limit, at(0), at(0)), Ok(true));
            // Clearing the queue during a pause ends the wait. A later
            // backlog starts with its own full timeout.
            assert_eq!(wait.blocked(limit, limit, at(29), at(149)), Ok(false));
            assert_eq!(wait.blocked(pending, limit, at(180), at(180)), Ok(true));
            assert_eq!(wait.blocked(pending, limit, at(209), at(209)), Ok(true));
        }
    }

    #[test]
    fn prepare_scoped_results_are_ordered_and_include_failed_work() {
        let mut progress = Vec::new();
        let work = [7, 5, 3, 2];
        let values = workers(2)
            .run(
                "shaders",
                &work,
                &mut |p| {
                    progress.push(p);
                    true
                },
                |n| (*n != 5).then_some(2 * n),
            )
            .unwrap();
        assert_eq!(values, [Some(14), None, Some(6), Some(4)]);
        assert_eq!(progress.first().unwrap().done, 0);
        assert_eq!(
            progress.last(),
            Some(&Progress {
                phase: "shaders",
                done: 4,
                total: 4,
                failed: 1
            })
        );
    }

    #[test]
    fn prepare_cancel_stops_dispatch_and_retries_from_the_inputs() {
        let work = [1, 2, 3];
        let done = std::sync::Mutex::new(Vec::new());
        let perform = |n: &u8| {
            done.lock().unwrap().push(*n);
            Some(*n)
        };
        let interrupted = workers(1).run("flush", &work, &mut |p| p.done == 0, perform);
        assert_eq!(interrupted, Err(Failure::Cancelled));
        assert_eq!(*done.lock().unwrap(), [1]);
        assert_eq!(
            workers(1)
                .run("flush", &work, &mut |_| true, perform)
                .unwrap(),
            [Some(1), Some(2), Some(3)]
        );
    }

    #[test]
    fn prepare_worker_panic_cannot_satisfy_completion() {
        let result = workers(2).run("shaders", &[1, 2, 3], &mut |_| true, |n| {
            assert_ne!(*n, 2);
            Some(())
        });
        assert_eq!(result, Err(Failure::Worker));
    }

    #[test]
    fn prepare_empty_or_invalid_input_has_no_device_path() {
        let mut plan = Plan::default();
        plan.include_unlisted(b"malformed");
        assert_eq!(plan.counts(), (0, 0));
        assert_eq!(plan.build(None, &mut |_| true), Err(Failure::Build));
    }

    #[test]
    fn prepare_requires_hits_not_retranslations_or_in_memory_bypasses() {
        let reads = [Some(1), Some(2), Some(0)]; // base, base + quad, standalone
        assert!(shader_writes_verified(&reads, (5, 8), (8, 8)));
        assert!(!shader_writes_verified(&reads, (5, 8), (7, 9)));
        assert!(!shader_writes_verified(&reads, (5, 8), (7, 8)));
        assert!(!shader_writes_verified(&[None], (5, 8), (5, 8)));
    }
}
