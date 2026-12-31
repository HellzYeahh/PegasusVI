//! Standalone preparation. Build the same pending descriptions as a title
//! creation, without the title queue, watchdog, overlay or creation journal.
//! A prepared blob is addressable even on first launch with no created files:
//! Pending::host_pipeline -> HostPipeline::build -> blobs::pipeline uses the
//! descriptor key directly. The manifest is only an accelerator.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

pub use super::created::recipes::{BUILD_BLAKE3, Catalog};
use super::pgsp::{self, DiscoveryCensus, PgspBuilder, SectionKey, ShaderVariant};
use super::{Container, Shader, blobs, make, make::Pending, manifest};

/// Fixed 33-byte append-only record layout for `prepare.attempts`:
/// byte `0` = ASCII tag (`'B'` begin, `'D'` driver, `'E'` end, `'S'` skip/quarantine),
/// bytes `1..33` = 32-byte ASCII hex pipeline key.
pub const ATTEMPT_RECORD_BYTES: usize = 33;
/// Filename inside the pipeline cache directory for crash-bisect journaling.
pub const ATTEMPTS_JOURNAL_FILE: &str = "prepare.attempts";

const TAG_BEGIN: u8 = b'B';
const TAG_DRIVER: u8 = b'D';
const TAG_END: u8 = b'E';
const TAG_SKIP: u8 = b'S';

/// Decoded state of a prior `prepare.attempts` crash-bisect journal.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AttemptsAnalysis {
    /// Pipeline keys permanently quarantined as single-key driver crash/hang culprits.
    pub quarantined: HashSet<String>,
    /// Pipeline keys that were concurrently in flight during a multi-worker crash and
    /// must be retried solo (`jobs = 1`) before resuming parallel compilation.
    pub suspects: Vec<String>,
    /// Key newly promoted to `quarantined` because it crashed while running solo.
    pub newly_quarantined: Option<String>,
}

/// Encodes one 33-byte crash-bisect journal record (`tag` + 32-byte ASCII key).
pub fn encode_attempt_record(tag: u8, key: &str) -> [u8; ATTEMPT_RECORD_BYTES] {
    let mut rec = [b'0'; ATTEMPT_RECORD_BYTES];
    rec[0] = tag;
    let bytes = key.as_bytes();
    let copy_len = bytes.len().min(32);
    rec[1..1 + copy_len].copy_from_slice(&bytes[..copy_len]);
    rec
}

/// Analyzes raw bytes of an append-only 33-byte `prepare.attempts` journal.
///
/// Any truncated trailing record (`len % 33 != 0`) from an abrupt crash/BSOD is safely
/// ignored. If exactly one key remained in flight (`B` without `E`/`S`), it crashed while
/// running solo and is immediately promoted into `quarantined` (`newly_quarantined`). If
/// multiple keys were concurrently in flight, they are returned as sorted `suspects` for
/// single-worker (`jobs = 1`) crash bisection on the next retry.
pub fn analyze_attempts_bytes(raw: &[u8]) -> AttemptsAnalysis {
    let mut quarantined = HashSet::new();
    let mut in_flight = HashSet::new();
    for chunk in raw.chunks_exact(ATTEMPT_RECORD_BYTES) {
        let tag = chunk[0];
        let Ok(key_str) = std::str::from_utf8(&chunk[1..]) else {
            continue;
        };
        let key = key_str.trim();
        if key.is_empty() {
            continue;
        }
        match tag {
            TAG_BEGIN | TAG_DRIVER => {
                if !quarantined.contains(key) {
                    in_flight.insert(key.to_owned());
                }
            }
            TAG_END => {
                in_flight.remove(key);
            }
            TAG_SKIP => {
                in_flight.remove(key);
                quarantined.insert(key.to_owned());
            }
            _ => {}
        }
    }

    let mut newly_quarantined = None;
    let mut suspects = Vec::new();
    if in_flight.len() == 1 {
        let culprit = in_flight.into_iter().next().unwrap();
        quarantined.insert(culprit.clone());
        newly_quarantined = Some(culprit);
    } else if in_flight.len() > 1 {
        suspects.extend(in_flight);
        suspects.sort_unstable();
    }

    AttemptsAnalysis {
        quarantined,
        suspects,
        newly_quarantined,
    }
}

/// Inspects `prepare.attempts` inside `pipeline_cache_dir` (read-only) for startup reporting.
pub fn inspect_attempts_journal(pipeline_cache_dir: &Path) -> AttemptsAnalysis {
    let path = pipeline_cache_dir.join(ATTEMPTS_JOURNAL_FILE);
    match fs::read(&path) {
        Ok(bytes) => analyze_attempts_bytes(&bytes),
        Err(_) => AttemptsAnalysis::default(),
    }
}

/// Thread-safe append-only 33-byte crash-bisect journal writer.
pub struct AttemptsJournal {
    path: PathBuf,
    file: Mutex<File>,
}

impl AttemptsJournal {
    /// Opens (or creates) `prepare.attempts` at `path`, analyzes any prior crash state,
    /// and immediately persists a permanent `S` quarantine record if a solo crash culprit
    /// was isolated.
    pub fn open_and_analyze(path: PathBuf) -> std::io::Result<(Self, AttemptsAnalysis)> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let existing = fs::read(&path).unwrap_or_default();
        let analysis = analyze_attempts_bytes(&existing);
        let truncated_len = existing.len() - (existing.len() % ATTEMPT_RECORD_BYTES);
        if truncated_len < existing.len()
            && let Ok(f) = OpenOptions::new().write(true).open(&path)
        {
            let _ = f.set_len(truncated_len as u64);
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let journal = Self {
            path,
            file: Mutex::new(file),
        };
        if let Some(ref culprit) = analysis.newly_quarantined {
            journal.append_record(TAG_SKIP, culprit)?;
        }
        Ok((journal, analysis))
    }

    fn append_record(&self, tag: u8, key: &str) -> std::io::Result<()> {
        let rec = encode_attempt_record(tag, key);
        let mut guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
        guard.write_all(&rec)?;
        guard.flush()
    }

    /// Appends and flushes a 33-byte `B` (begin) record before compiling `key`.
    pub fn record_begin(&self, key: &str) {
        let _ = self.append_record(TAG_BEGIN, key);
    }

    /// Appends and flushes a 33-byte `D` (driver compile) record for `key`.
    pub fn record_driver(&self, key: &str) {
        let _ = self.append_record(TAG_DRIVER, key);
    }

    /// Appends and flushes a 33-byte `E` (end) record after `key` finishes cleanly.
    pub fn record_end(&self, key: &str) {
        let _ = self.append_record(TAG_END, key);
    }

    /// Compacts `prepare.attempts` after a clean completed run, keeping only permanent
    /// `S` quarantine records so clean `B`/`E` history does not grow across retries.
    pub fn compact_keeping_quarantine(&self, quarantined: &HashSet<String>) {
        let mut sorted: Vec<&String> = quarantined.iter().collect();
        sorted.sort_unstable();
        let mut buf = Vec::with_capacity(sorted.len() * ATTEMPT_RECORD_BYTES);
        for key in sorted {
            buf.extend_from_slice(&encode_attempt_record(TAG_SKIP, key));
        }
        let guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        if fs::write(&tmp, &buf).is_ok() {
            // Re-open after atomic replacement so the held handle stays valid if reused.
            drop(guard);
            if fs::rename(&tmp, &self.path).is_err() {
                let _ = fs::remove_file(&tmp);
                return;
            }
            if let Ok(reopened) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
            {
                *self.file.lock().unwrap_or_else(|e| e.into_inner()) = reopened;
            }
        }
    }
}

/// Cost multiplier per shader stage used for costly-stages-first offline prepare scheduling
/// (compute and mesh stages compile heaviest in driver backends and must launch at `t = 0`).
#[inline]
fn stage_cost_weight(stage: &str) -> usize {
    match stage {
        "compute" => 4,
        "mesh" => 3,
        "pixel" => 2,
        _ => 1,
    }
}

#[inline]
fn shader_compile_cost(sh: &Shader) -> u64 {
    let bytes = sh.console_code().len().max(1) as u64;
    bytes.saturating_mul(stage_cost_weight(sh.stage) as u64)
}

/// Sorts shader containers costly-stages-first (`compute` > `mesh` > `pixel` > `vertex`
/// weighted by console bytecode length, deterministic tie-break on hash) so large shaders
/// never strand at the tail of parallel preparation.
pub(crate) fn sort_shaders_costly_first(shaders: &mut [Arc<Shader>]) {
    shaders.sort_unstable_by(|a, b| {
        shader_compile_cost(b)
            .cmp(&shader_compile_cost(a))
            .then_with(|| stage_cost_weight(b.stage).cmp(&stage_cost_weight(a.stage)))
            .then_with(|| a.hash.cmp(&b.hash))
    });
}

#[inline]
fn pipeline_kind_weight(kind: &str) -> u8 {
    match kind {
        "compute" => 3,
        "mesh" => 2,
        "graphics" => 1,
        _ => 0,
    }
}

/// Orders pipelines **costly-stages-first**:
/// 1. Pipelines that introduce the heaviest previously-unseen shader stages run FIRST so
///    parallel workers compile every heavy DXIL/driver stage concurrently from `t = 0`.
/// 2. Remaining pipelines follow in descending total-stage-cost order (deterministic
///    tie-break on `run_key`).
pub(crate) fn sort_pipelines_costly_first(queue: &mut Vec<&Arc<Pending>>) {
    let pipe_cost = |p: &Arc<Pending>| -> (u64, u64, u8) {
        let mut max_stage = 0u64;
        let mut sum_stage = 0u64;
        for sh in p.prepare_stages() {
            let c = shader_compile_cost(sh);
            max_stage = max_stage.max(c);
            sum_stage = sum_stage.saturating_add(c);
        }
        (max_stage, sum_stage, pipeline_kind_weight(p.prepare_kind()))
    };

    // Initial descending sort by (heaviest stage, total stage cost, kind, run_key).
    queue.sort_unstable_by(|a, b| {
        pipe_cost(b)
            .cmp(&pipe_cost(a))
            .then_with(|| a.run_key().cmp(b.run_key()))
    });

    // Hoist the first pipeline introducing each unseen shader ahead of repeat permutations
    // so every expensive shader compiles early while preserving costly-first order within both groups.
    let mut seen_shaders = HashSet::with_capacity(queue.len());
    let mut introducers = Vec::with_capacity(queue.len());
    let mut followers = Vec::new();
    for p in queue.drain(..) {
        let mut introduces_unseen = false;
        for sh in p.prepare_stages() {
            if seen_shaders.insert(sh.hash.clone()) {
                introduces_unseen = true;
            }
        }
        if introduces_unseen {
            introducers.push(p);
        } else {
            followers.push(p);
        }
    }
    queue.extend(introducers);
    queue.extend(followers);
}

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

/// Maximum isolated stale/corrupt pipeline recipes tolerated before failing `Prepare Game`.
///
/// Small synthetic/smoke plans (`< 100` pipelines) stay strict (`0` skips allowed).
/// Full catalogs (`>= 100` pipelines, e.g. `99,672` entries) tolerate up to `0.1%`
/// (`1..=32`) isolated stale recipes so 1 stale local entry in `created-pipelines.bin`
/// never fails an otherwise complete preparation. Disk persistence errors (`write_lost`)
/// are NEVER tolerated.
pub fn max_tolerable_recipe_skips(total_pipelines: usize) -> usize {
    if total_pipelines < 100 {
        0
    } else {
        (total_pipelines / 1000).clamp(1, 32)
    }
}

/// Pure readiness gate for pipeline build verification with resilient single-recipe skip.
pub fn pipeline_failures_tolerable(
    verified_ok: usize,
    total_pipelines: usize,
    write_lost: bool,
) -> bool {
    if write_lost || total_pipelines == 0 || verified_ok == 0 {
        return false;
    }
    let skipped = total_pipelines.saturating_sub(verified_ok);
    skipped <= max_tolerable_recipe_skips(total_pipelines)
}

#[derive(Default)]
pub struct Plan {
    shaders: Vec<Arc<Shader>>,
    shader_names: HashSet<String>,
    recipe_shader_names: HashSet<String>,
    queue: Vec<Arc<Pending>>,
    keys: HashSet<String>,
    census: DiscoveryCensus,
    census_seen: HashSet<[u8; 32]>,
}

impl Plan {
    pub fn counts(&self) -> (usize, usize) {
        (self.shaders.len(), self.queue.len())
    }

    /// Number of unique shader containers referenced directly by recipes.
    pub fn recipe_shader_count(&self) -> usize {
        self.recipe_shader_names.len()
    }

    /// Per-stage census of every unique shader container discovered in the install.
    pub fn census(&self) -> DiscoveryCensus {
        self.census
    }

    /// Records a discovered unique container into the discovery census (idempotent by digest).
    pub fn note_discovered_container(&mut self, digest: [u8; 32], bytes: &[u8], in_recipes: bool) {
        if self.census_seen.insert(digest) {
            self.census.record_container(bytes);
            if in_recipes {
                self.census.recipe_matched += 1;
            }
        }
    }

    fn add_stage(&mut self, shader: &Arc<Shader>, from_recipe: bool) {
        if from_recipe {
            self.recipe_shader_names.insert(shader.hash.clone());
        }
        if self.shader_names.insert(shader.hash.clone()) {
            self.shaders.push(Arc::clone(shader));
        }
    }

    fn enqueue(&mut self, p: Arc<Pending>, from_recipe: bool) {
        if self.keys.insert(p.run_key().to_owned()) {
            for stage in p.prepare_stages() {
                self.add_stage(stage, from_recipe);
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
                        self.enqueue(Arc::new(Pending::quad_of(&base)), true);
                    }
                    self.enqueue(base, true);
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

    /// Includes any shader container not referenced by a portable recipe so
    /// `Prepare Game` pre-translates all `25,899` install containers into `PGSP01`.
    /// Single-stage compute programs also enqueue their pipeline; unsupported stages
    /// (such as pure `GS` containers) are tallied in [`Self::census`] without failing
    /// recipe completeness.
    pub fn include_unlisted(&mut self, bytes: &[u8]) {
        let digest = *blake3::hash(bytes).as_bytes();
        let is_new_for_census = self.census_seen.insert(digest);
        if is_new_for_census {
            self.census.record_container(bytes);
        }
        let Ok(container) = Container::parse(bytes) else {
            if is_new_for_census {
                self.census.unlisted_unsupported += 1;
            }
            return;
        };
        let Ok(programs) = pegasus_shader::native_programs_from_container(&container) else {
            if is_new_for_census {
                self.census.unlisted_unsupported += 1;
            }
            return;
        };
        let mut stages = programs
            .iter()
            .filter_map(|p| crate::shader_replace::stage_name(p.stage));
        let Some(stage) = stages.next() else {
            if is_new_for_census {
                self.census.unlisted_unsupported += 1;
            }
            return;
        };
        if stages.next().is_some() {
            if is_new_for_census {
                self.census.unlisted_unsupported += 1;
            }
            return;
        }
        let shader = super::shader(stage, bytes);
        if self.recipe_shader_names.contains(&shader.hash) {
            return;
        }
        if is_new_for_census {
            self.census.unlisted_translatable += 1;
        }
        if stage == "compute" {
            let stages = vec![shader];
            if !super::is_bvh_builder_pipeline(&stages) {
                self.enqueue(Arc::new(Pending::new(stages, None)), false);
            }
        } else {
            self.add_stage(&shader, false);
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
                selected.enqueue(Arc::clone(p), true);
                *n += 1;
            }
        }
        selected
    }

    /// Called once in the dedicated prepare process after configuring the same
    /// cache paths, console and overrides as Run. Never called by --check.
    pub fn build(&self, jobs: Option<usize>, poll: &mut Poll<'_>) -> Result<()> {
        let _offline_prep = crate::inquisitor_bridge::OfflinePrepareGuard::enter();
        if self.shaders.is_empty() {
            return Err(Failure::Build);
        }
        open_device()?;
        let folder = blobs::blob_folder().ok_or(Failure::Write)?;
        manifest::read_in();
        let mut excluded = HashMap::new();
        let mut pruned_ui = 0usize;
        let journal_and_analysis = blobs::cache_root().and_then(|root| {
            AttemptsJournal::open_and_analyze(root.join(ATTEMPTS_JOURNAL_FILE)).ok()
        });
        let (journal, analysis) = match journal_and_analysis {
            Some((j, a)) => (Some(j), a),
            None => (None, AttemptsAnalysis::default()),
        };
        if let Some(ref culprit) = analysis.newly_quarantined {
            eprintln!(
                "Prepare bisect: isolated single-key crash culprit {culprit}; permanently quarantined in {ATTEMPTS_JOURNAL_FILE}"
            );
        }
        if !analysis.quarantined.is_empty() {
            eprintln!(
                "Prepare bisect: skipping {} quarantined pipeline key(s) from {ATTEMPTS_JOURNAL_FILE}",
                analysis.quarantined.len()
            );
        }
        if !analysis.suspects.is_empty() {
            eprintln!(
                "Prepare bisect: testing {} prior-crash suspect pipeline(s) solo (jobs=1) first",
                analysis.suspects.len()
            );
        }

        let mut quarantined_skipped = 0usize;
        let mut queue: Vec<_> = self
            .queue
            .iter()
            .filter(|p| {
                if let Some(reason) = p.prepare_exclusion() {
                    *excluded.entry(reason).or_insert(0usize) += 1;
                    false
                } else if p.prepare_ui_pruned().is_some() {
                    pruned_ui += 1;
                    false
                } else if analysis.quarantined.contains(p.run_key()) {
                    quarantined_skipped += 1;
                    false
                } else {
                    true
                }
            })
            .collect();
        for (reason, count) in &excluded {
            eprintln!("Prepare omitted {count} pipelines by runtime policy ({reason})");
        }
        if pruned_ui > 0 {
            eprintln!("Prepare pruned {pruned_ui} unreachable UI/Scaleform pipelines");
        }

        // Schedule heaviest shaders and first-introducing pipelines first so no huge
        // shader strands at the tail end of preparation while other workers sit idle.
        let mut sorted_shaders = self.shaders.clone();
        sort_shaders_costly_first(&mut sorted_shaders);
        sort_pipelines_costly_first(&mut queue);

        let (threads, stack) = make::prepare_threads();
        let pool = Pool {
            jobs: jobs.unwrap_or(threads).clamp(1, 64),
            stack,
        };
        let before = crate::shader_cache::counts();
        let shaders = pool.run("shaders", &sorted_shaders, poll, |sh| {
            let mut standalone = false;
            sh.translate_primary(&mut standalone)
                .map(|_| (Arc::clone(sh), standalone))
        })?;

        let run_one_pipeline = |p: &&Arc<Pending>| {
            if let Some(ref j) = journal {
                j.record_begin(p.run_key());
                j.record_driver(p.run_key());
            }
            let out = p.prepare_blob();
            if let Some(ref j) = journal {
                j.record_end(p.run_key());
            }
            out
        };

        let built = if analysis.suspects.is_empty() {
            pool.run("pipelines", &queue, poll, run_one_pipeline)
        } else {
            // Crash-bisect mode: isolate suspects solo (jobs=1) before launching parallel workers.
            let suspect_set: HashSet<&str> = analysis.suspects.iter().map(String::as_str).collect();
            let mut suspect_queue = Vec::new();
            let mut rest_queue = Vec::new();
            for p in queue.drain(..) {
                if suspect_set.contains(p.run_key()) {
                    suspect_queue.push(p);
                } else {
                    rest_queue.push(p);
                }
            }
            let total_pipes = suspect_queue.len() + rest_queue.len();
            let solo_pool = Pool { jobs: 1, stack };
            let suspect_built = solo_pool.run(
                "pipelines",
                &suspect_queue,
                &mut |p| {
                    poll(Progress {
                        total: total_pipes,
                        ..p
                    })
                },
                run_one_pipeline,
            );
            let suspect_offset = suspect_queue.len();
            let suspect_failed = suspect_built
                .as_ref()
                .map_or(0, |v| v.iter().filter(|x| x.is_none()).count());
            queue = suspect_queue;
            match suspect_built {
                Ok(mut first) => {
                    let rest = pool.run(
                        "pipelines",
                        &rest_queue,
                        &mut |p| {
                            poll(Progress {
                                done: suspect_offset + p.done,
                                total: total_pipes,
                                failed: suspect_failed + p.failed,
                                ..p
                            })
                        },
                        run_one_pipeline,
                    );
                    queue.extend(rest_queue);
                    rest.map(|more| {
                        first.extend(more);
                        first
                    })
                }
                Err(err) => {
                    queue.extend(rest_queue);
                    Err(err)
                }
            }
        };
        // Stop submitting first, even on cancel or a worker failure. Never
        // publish a manifest based on inflight data or a timed-out drain.
        let drained = drain(poll);
        let built = built?;
        drained?;
        if let Some(ref j) = journal {
            j.compact_keeping_quarantine(&analysis.quarantined);
        }
        eprintln!(
            "Prepare driver loaded={} compiled={}",
            blobs::LOADED.load(std::sync::atomic::Ordering::Relaxed),
            blobs::MADE.load(std::sync::atomic::Ordering::Relaxed)
        );
        if blobs::persistence_failed() {
            return Err(Failure::Write);
        }

        let entries: Vec<_> = shaders.iter().flatten().collect();
        // Pack all translated primary/baseline/quad `PSH4` variants into the atomic
        // dual-heap `PGSP01` mmap packfile (preserving any sibling ABI sections on disk).
        if let Err(err) = write_pgsp01_pack(&entries) {
            tracing::warn!(%err, "Prepare PGSP01 pack write failed; keeping loose PSH4 fallback");
        }
        let replacements = entries.iter().filter(|(_, standalone)| *standalone).count();
        let initial = crate::shader_cache::counts();
        eprintln!(
            "Prepare shaders hits={} misses={} standalone={replacements} pgsp_hits={}",
            initial.0 - before.0,
            initial.1 - before.1,
            crate::shader_cache::pgsp_hits(),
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
            |recipe| {
                recipe
                    .as_ref()?
                    .verified_primary(|k| blobs::persisted(folder, k))
            },
        )?;
        let mut lost = false;
        for ((p, blob), valid) in queue.iter().zip(&built).zip(&verified) {
            if valid.is_some() {
                manifest::note(p.run_key(), valid.clone(), false);
            } else {
                lost |= blob.is_some();
                manifest::forget(p.run_key());
            }
        }
        manifest::write_out()
            .transpose()
            .map_err(|_| Failure::Write)?;
        let recipe_failures = sorted_shaders
            .iter()
            .zip(&shaders)
            .filter(|(sh, out)| out.is_none() && self.recipe_shader_names.contains(&sh.hash))
            .count();
        let unlisted_failures =
            shaders.iter().filter(|out| out.is_none()).count() - recipe_failures;
        if unlisted_failures > 0 {
            eprintln!(
                "Prepare note: {unlisted_failures} unlisted shaders skipped translation (recipes 100% intact)"
            );
        }
        let built_ok = verified.iter().filter(|v| v.is_some()).count();
        let skipped_pipelines = queue.len().saturating_sub(built_ok);
        let pipelines_ok = (queue.is_empty() && (pruned_ui > 0 || quarantined_skipped > 0))
            || pipeline_failures_tolerable(built_ok, queue.len(), lost);
        if skipped_pipelines > 0 && pipelines_ok {
            eprintln!(
                "Prepare note: skipped {skipped_pipelines}/{} stale pipeline recipe(s); {built_ok} verified and persisted",
                queue.len()
            );
            // Emit a clean verified flush summary so the prepare wire protocol concludes
            // with `complete flush N N 0 ok` after forgetting the isolated stale recipe(s).
            let verified_total = entries.len() + built_ok;
            if !poll(Progress {
                phase: "flush",
                done: verified_total,
                total: verified_total,
                failed: 0,
            }) {
                return Err(Failure::Cancelled);
            }
        }
        if lost {
            Err(Failure::Write)
        } else if recipe_failures != 0
            || (self.recipe_shader_names.is_empty() && entries.len() != self.shaders.len())
            || self.queue.is_empty()
            || !pipelines_ok
        {
            Err(Failure::Build)
        } else if !excluded.is_empty() {
            Err(Failure::Excluded)
        } else {
            Ok(())
        }
    }
}

/// Persists all translated `PSH4` variants into the memory-mapped `PGSP01` packfile
/// (`cache/shaders/shaders.pgsp`), preserving sibling dual-heap ABI sections, and
/// hot-reloads the mmap pack into [`crate::shader_cache`].
fn write_pgsp01_pack(entries: &[&(Arc<Shader>, bool)]) -> std::io::Result<()> {
    let Some(dir) = crate::shader_cache::cache_dir() else {
        return Ok(());
    };
    let title_hash = pgsp::parse_blake3_hex(BUILD_BLAKE3).unwrap_or([0u8; 32]);
    let active_key = SectionKey::active();
    let mut builder = PgspBuilder::new(title_hash);
    let Some(sec_idx) = builder.add_section(active_key) else {
        return Ok(());
    };

    // Preserve existing sibling ABI sections (e.g. AMD 2M alongside NV 1M) before replacing.
    if let Some(existing) = crate::shader_cache::active_pgsp_pack() {
        builder.import_other_sections_from(&existing, active_key.profile);
    }

    for &(shader, standalone) in entries {
        if *standalone {
            continue;
        }
        let twin = super::resolve_full_rt_twin(&shader.hash, shader.stage);
        let (eff_hash, eff_code) = match &twin {
            Some((name, program)) => (*name, program.console_code()),
            None => (shader.hash.as_str(), shader.console_code()),
        };
        if eff_code.is_empty() {
            continue;
        }
        if let Some(tr) = shader.translated.get().and_then(Option::as_ref)
            && !tr.from_override
        {
            let variant = if shader.primary_promoted(eff_hash, twin.is_some()) {
                ShaderVariant::Promoted
            } else {
                ShaderVariant::Baseline
            };
            let wire = crate::shader_cache::encode_wire_bytes(&tr.host);
            let lds_fix = tr.host.lds_meetings[0] + tr.host.lds_meetings[1] > 0;
            builder.push_entry(
                sec_idx,
                pgsp::make_pack_entry(eff_code, variant, tr.host.stage, false, lds_fix, wire),
            );
        }
        if let Some(tr) = shader.baseline.get().and_then(Option::as_ref)
            && !tr.from_override
        {
            let wire = crate::shader_cache::encode_wire_bytes(&tr.host);
            let lds_fix = tr.host.lds_meetings[0] + tr.host.lds_meetings[1] > 0;
            builder.push_entry(
                sec_idx,
                pgsp::make_pack_entry(
                    eff_code,
                    ShaderVariant::Baseline,
                    tr.host.stage,
                    false,
                    lds_fix,
                    wire,
                ),
            );
        }
        if let Some(tr) = shader.masked.get().and_then(Option::as_ref)
            && !tr.from_override
            && !shader.console_code().is_empty()
        {
            let wire = crate::shader_cache::encode_wire_bytes(&tr.host);
            let lds_fix = tr.host.lds_meetings[0] + tr.host.lds_meetings[1] > 0;
            builder.push_entry(
                sec_idx,
                pgsp::make_pack_entry(
                    shader.console_code(),
                    ShaderVariant::QuadMasked,
                    tr.host.stage,
                    false,
                    lds_fix,
                    wire,
                ),
            );
        }
        if let Some(tr) = shader.mesh_pixel.get().and_then(Option::as_ref)
            && !tr.from_override
            && !shader.console_code().is_empty()
        {
            let variant = if shader.primary_promoted(&shader.hash, false) {
                ShaderVariant::MeshPixel
            } else {
                ShaderVariant::MeshPixelBaseline
            };
            let wire = crate::shader_cache::encode_wire_bytes(&tr.host);
            let lds_fix = tr.host.lds_meetings[0] + tr.host.lds_meetings[1] > 0;
            builder.push_entry(
                sec_idx,
                pgsp::make_pack_entry(
                    shader.console_code(),
                    variant,
                    tr.host.stage,
                    false,
                    lds_fix,
                    wire,
                ),
            );
        }
        if let Some(tr) = shader.mesh_baseline.get().and_then(Option::as_ref)
            && !tr.from_override
            && !shader.console_code().is_empty()
        {
            let wire = crate::shader_cache::encode_wire_bytes(&tr.host);
            let lds_fix = tr.host.lds_meetings[0] + tr.host.lds_meetings[1] > 0;
            builder.push_entry(
                sec_idx,
                pgsp::make_pack_entry(
                    shader.console_code(),
                    ShaderVariant::MeshPixelBaseline,
                    tr.host.stage,
                    false,
                    lds_fix,
                    wire,
                ),
            );
        }
        if let Some(tr) = shader.mesh_masked.get().and_then(Option::as_ref)
            && !tr.from_override
            && !shader.console_code().is_empty()
        {
            let wire = crate::shader_cache::encode_wire_bytes(&tr.host);
            let lds_fix = tr.host.lds_meetings[0] + tr.host.lds_meetings[1] > 0;
            builder.push_entry(
                sec_idx,
                pgsp::make_pack_entry(
                    shader.console_code(),
                    ShaderVariant::MeshPixelQuad,
                    tr.host.stage,
                    false,
                    lds_fix,
                    wire,
                ),
            );
        }
    }

    let dest = pgsp::default_pack_path(dir);
    crate::shader_cache::unload_pgsp_pack();
    let stats = builder.write_atomic(&dest)?;
    crate::shader_cache::reload_pgsp_pack();
    eprintln!(
        "Prepare PGSP01 wrote {} section(s), {} entries ({:.1} MiB -> {:.1} MiB, profile={})",
        stats.sections,
        stats.entries,
        stats.raw_bytes as f64 / (1024.0 * 1024.0),
        stats.file_bytes as f64 / (1024.0 * 1024.0),
        active_key.profile.tag(),
    );
    Ok(())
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
    if shader.mesh_pixel.get().is_some_and(Option::is_some) {
        if shader.primary_promoted(&shader.hash, false) {
            shader_cache::host_shader_mesh_pixel(shader.console_code()).ok()?;
        } else {
            shader_cache::host_shader_mesh_pixel_baseline(shader.console_code()).ok()?;
        }
        reads += 1;
    }
    if shader.mesh_baseline.get().is_some_and(Option::is_some) {
        shader_cache::host_shader_mesh_pixel_baseline(shader.console_code()).ok()?;
        reads += 1;
    }
    if shader.mesh_masked.get().is_some_and(Option::is_some) {
        shader_cache::host_shader_mesh_pixel_quad_masked(shader.console_code()).ok()?;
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

    #[test]
    fn prepare_resilient_single_recipe_skip_fixes_isolated_stale_entry_without_hiding_errors() {
        // Small catalogs (< 100 pipelines) stay zero-tolerance.
        assert_eq!(max_tolerable_recipe_skips(0), 0);
        assert_eq!(max_tolerable_recipe_skips(10), 0);
        assert_eq!(max_tolerable_recipe_skips(99), 0);
        assert!(pipeline_failures_tolerable(10, 10, false));
        assert!(!pipeline_failures_tolerable(9, 10, false));

        // Full catalog (99,672 entries): 1 stale local recipe is tolerated (cap 32).
        assert_eq!(max_tolerable_recipe_skips(100), 1);
        assert_eq!(max_tolerable_recipe_skips(99_672), 32);
        assert!(pipeline_failures_tolerable(99_671, 99_672, false));
        assert!(pipeline_failures_tolerable(99_640, 99_672, false));
        // Exceeding tolerance fails cleanly.
        assert!(!pipeline_failures_tolerable(99_639, 99_672, false));
        // Persistence write failures (`write_lost = true`) are NEVER tolerated.
        assert!(!pipeline_failures_tolerable(99_671, 99_672, true));
        assert!(!pipeline_failures_tolerable(99_672, 99_672, true));
        // Zero built pipelines never passes.
        assert!(!pipeline_failures_tolerable(0, 99_672, false));
    }

    #[test]
    fn attempts_journal_33_byte_records_bisect_multi_worker_crash_to_single_culprit() {
        assert_eq!(ATTEMPT_RECORD_BYTES, 33);
        let k1 = "11111111111111111111111111111111";
        let k2 = "22222222222222222222222222222222";
        let k3 = "33333333333333333333333333333333";

        let r1 = encode_attempt_record(TAG_BEGIN, k1);
        assert_eq!(r1.len(), 33);
        assert_eq!(r1[0], b'B');
        assert_eq!(&r1[1..], k1.as_bytes());

        // Scenario 1: Parallel run starts k1, k2, k3; k1 completes; driver crashes while k2 & k3 are in flight,
        // leaving a truncated 11-byte partial tail on disk.
        let mut raw = Vec::new();
        raw.extend_from_slice(&encode_attempt_record(TAG_BEGIN, k1));
        raw.extend_from_slice(&encode_attempt_record(TAG_BEGIN, k2));
        raw.extend_from_slice(&encode_attempt_record(TAG_BEGIN, k3));
        raw.extend_from_slice(&encode_attempt_record(TAG_END, k1));
        raw.extend_from_slice(&encode_attempt_record(TAG_DRIVER, k2));
        raw.extend_from_slice(b"B4444444444"); // 11-byte partial tail from abrupt crash

        let a1 = analyze_attempts_bytes(&raw);
        assert!(a1.quarantined.is_empty());
        assert_eq!(a1.newly_quarantined, None);
        assert_eq!(a1.suspects, vec![k2.to_owned(), k3.to_owned()]);

        // Scenario 2: Solo bisect retries k2 (passes: B -> E), then starts k3 (B) and crashes!
        let dir =
            std::env::temp_dir().join(format!("pegasus-attempts-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(ATTEMPTS_JOURNAL_FILE);
        fs::write(&path, &raw).unwrap();

        let (j2, a2) = AttemptsJournal::open_and_analyze(path.clone()).unwrap();
        assert_eq!(a2.suspects, vec![k2.to_owned(), k3.to_owned()]);
        // Truncated tail was cleanly trimmed to a multiple of 33 bytes.
        assert_eq!(
            fs::metadata(&path).unwrap().len() as usize % ATTEMPT_RECORD_BYTES,
            0
        );
        j2.record_begin(k2);
        j2.record_end(k2);
        j2.record_begin(k3);
        j2.record_driver(k3);
        drop(j2); // simulate hard crash during k3!

        // Scenario 3: Next boot isolates k3 as the sole in-flight culprit and quarantines ONLY k3!
        let (j3, a3) = AttemptsJournal::open_and_analyze(path.clone()).unwrap();
        assert_eq!(a3.newly_quarantined.as_deref(), Some(k3));
        assert!(a3.quarantined.contains(k3));
        assert!(!a3.quarantined.contains(k2));
        assert!(a3.suspects.is_empty());

        // Compaction preserves permanent quarantine record S for k3 while discarding B/D/E noise.
        j3.compact_keeping_quarantine(&a3.quarantined);
        drop(j3);
        let final_bytes = fs::read(&path).unwrap();
        assert_eq!(final_bytes.len(), ATTEMPT_RECORD_BYTES);
        assert_eq!(final_bytes[0], TAG_SKIP);
        assert_eq!(&final_bytes[1..], k3.as_bytes());
        let a4 = inspect_attempts_journal(&dir);
        assert!(a4.quarantined.contains(k3));
        assert!(a4.suspects.is_empty());
        assert_eq!(a4.newly_quarantined, None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn costly_first_sorting_schedules_heaviest_unseen_stages_before_repeats() {
        let small_vs = super::super::shader("vertex", &[1u8; 64]);
        let small_ps = super::super::shader("pixel", &[2u8; 64]);
        let big_mesh = super::super::shader("mesh", &[3u8; 4096]);
        let huge_cs = super::super::shader("compute", &[4u8; 4096]);

        let mut shaders = vec![
            Arc::clone(&small_vs),
            Arc::clone(&big_mesh),
            Arc::clone(&small_ps),
            Arc::clone(&huge_cs),
        ];
        sort_shaders_costly_first(&mut shaders);
        assert_eq!(shaders[0].stage, "compute");
        assert_eq!(shaders[1].stage, "mesh");

        let p_small = Arc::new(Pending::from_description(
            vec![Arc::clone(&small_vs), Arc::clone(&small_ps)],
            None,
            "s0",
        ));
        let p_mesh_a = Arc::new(Pending::from_description(
            vec![Arc::clone(&big_mesh), Arc::clone(&small_ps)],
            None,
            "m0",
        ));
        let p_mesh_b = Arc::new(Pending::from_description(
            vec![Arc::clone(&big_mesh), Arc::clone(&small_ps)],
            None,
            "m1",
        ));
        let p_cs = Arc::new(Pending::from_description(
            vec![Arc::clone(&huge_cs)],
            None,
            "",
        ));

        let mut q = vec![&p_small, &p_mesh_b, &p_mesh_a, &p_cs];
        sort_pipelines_costly_first(&mut q);
        // Compute (heaviest unseen) -> first mesh introducer -> small VS introducer -> repeat mesh variant last!
        assert_eq!(q[0].run_key(), p_cs.run_key());
        assert_eq!(q[1].prepare_kind(), "mesh");
        assert_eq!(q[2].run_key(), p_small.run_key());
        assert_eq!(q[3].prepare_kind(), "mesh");
    }
}
