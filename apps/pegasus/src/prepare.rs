//! Prepare Game has no loader or title execution path. All output counts
//! describe this invocation, never a persistent promise about future draws.

use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use pegasus_core::Config;
use pegasus_gpu::pipeline::prepare::{BUILD_BLAKE3, Catalog, Failure, Plan, Progress, Sources};

#[derive(clap::Args)]
pub struct Options {
    /// Absolute path to the installed game_scarlett_master.exe (read as data only).
    exe: PathBuf,
    #[arg(long, value_enum)]
    console: Option<crate::Console>,
    /// Portable recipe file. Defaults to prepare.recipes next to pegasus.exe.
    #[arg(long)]
    catalog: Option<PathBuf>,
    /// Limit worker threads (1-64). Defaults to the runtime preload policy.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64))]
    jobs: Option<u8>,
    /// Only verify build, sources and queue. No device, cache writes or ready state.
    #[arg(long)]
    check: bool,
    /// Device smoke test of up to two real recipes per pipeline kind. Never reports ready.
    #[arg(long, conflicts_with = "check", requires = "catalog")]
    smoke: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Complete,
    Checked,
    Partial(&'static str),
    Cancelled,
    Error(&'static str),
}

impl End {
    fn status(self) -> (&'static str, &'static str, i32) {
        match self {
            Self::Complete => ("complete", "ok", 0),
            Self::Checked => ("checked", "ok", 0),
            Self::Partial(why) => ("partial", why, 3),
            Self::Cancelled => ("cancelled", "cancelled", 4),
            Self::Error(why) => ("error", why, 1),
        }
    }
}

impl From<Failure> for End {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Cancelled => Self::Cancelled,
            Failure::NoDevice => Self::Error("device_unavailable"),
            Failure::Worker => Self::Error("worker_failed"),
            Failure::Write => Self::Error("write_failed"),
            Failure::Build => Self::Partial("build_failed"),
            Failure::Excluded => Self::Partial("runtime_excluded"),
        }
    }
}

type Result<T> = std::result::Result<T, End>;

enum Control {
    Pause,
    Resume,
    Cancel,
}

fn controls(input: impl BufRead, tx: mpsc::SyncSender<Control>) {
    for line in input.lines().map_while(std::result::Result::ok) {
        let command = match line.trim() {
            "pause" => Control::Pause,
            "resume" => Control::Resume,
            "cancel" => Control::Cancel,
            _ => continue,
        };
        if tx.send(command).is_err() || line.trim() == "cancel" {
            break;
        }
    }
}

struct Session<W> {
    output: W,
    controls: mpsc::Receiver<Control>,
    progress: Progress,
    sent: Option<Instant>,
    cancelled: bool,
}

impl<W: Write> Session<W> {
    fn emit(&mut self, state: &str, reason: &str) -> io::Result<()> {
        let Progress {
            phase,
            done,
            total,
            failed,
        } = self.progress;
        writeln!(
            self.output,
            "PEGASUS_PREPARE_V1 {state} {phase} {done} {total} {failed} {reason}"
        )?;
        self.output.flush()?;
        self.sent = Some(Instant::now());
        Ok(())
    }

    fn poll(&mut self, progress: Progress) -> bool {
        let update = progress.phase != self.progress.phase
            || (progress != self.progress && progress.done == progress.total)
            || self
                .sent
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(150));
        self.progress = progress;
        if self.cancelled {
            return false;
        }
        if update && self.emit("running", "ok").is_err() {
            self.cancelled = true;
            return false;
        }
        while let Ok(command) = self.controls.try_recv() {
            match command {
                Control::Pause => {
                    if self.emit("paused", "ok").is_err() {
                        self.cancelled = true;
                        break;
                    }
                    loop {
                        match self.controls.recv() {
                            Ok(Control::Pause) => (),
                            Ok(Control::Resume) => {
                                self.cancelled = self.emit("running", "ok").is_err();
                                break;
                            }
                            Ok(Control::Cancel) | Err(_) => {
                                self.cancelled = true;
                                break;
                            }
                        }
                    }
                }
                Control::Cancel => self.cancelled = true,
                Control::Resume => (),
            }
            if self.cancelled {
                break;
            }
        }
        !self.cancelled
    }

    fn advance(&mut self, phase: &'static str, done: usize, total: usize) -> Result<()> {
        if self.poll(Progress {
            phase,
            done,
            total,
            failed: 0,
        }) {
            Ok(())
        } else {
            Err(End::Cancelled)
        }
    }

    fn finish(&mut self, outcome: End) -> i32 {
        let (state, reason, exit) = outcome.status();
        if self.emit(state, reason).is_ok() {
            exit
        } else {
            1
        }
    }
}

pub fn run(options: Options) -> i32 {
    let (tx, rx) = mpsc::sync_channel(16);
    let mut session = Session {
        output: io::stdout(),
        controls: rx,
        progress: Progress {
            phase: "validate",
            ..Progress::default()
        },
        sent: None,
        cancelled: false,
    };
    if std::thread::Builder::new()
        .name("prepare-input".into())
        .spawn(move || controls(io::stdin().lock(), tx))
        .is_err()
    {
        return session.finish(End::Error("worker_failed"));
    }
    let outcome = match prepare(&options, &mut session) {
        Ok(()) => End::Complete,
        Err(end) => end,
    };
    session.finish(outcome)
}

fn install(exe: &Path, session: &mut Session<impl Write>) -> Result<PathBuf> {
    let invalid = End::Error("invalid_install");
    if !exe.is_absolute()
        || !exe
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("game_scarlett_master.exe"))
    {
        return Err(invalid);
    }
    let mut file = fs::File::open(exe).map_err(|_| invalid)?;
    let meta = file.metadata().map_err(|_| invalid)?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > 256 << 20 {
        return Err(invalid);
    }
    let mut hash = blake3::Hasher::new();
    let mut block = vec![0; 1 << 20];
    let mut size = 0;
    loop {
        session.advance("validate", size, meta.len() as usize)?;
        let n = file.read(&mut block).map_err(|_| invalid)?;
        if n == 0 {
            break;
        }
        size += n;
        if size > meta.len() as usize {
            return Err(invalid);
        }
        hash.update(&block[..n]);
    }
    let digest = hash.finalize().to_hex();
    if digest.as_str() != BUILD_BLAKE3 || pegasus_game::identify(&digest).is_none() {
        return Err(End::Error("unsupported_build"));
    }
    Ok(exe.parent().ok_or(invalid)?.to_owned())
}

/// Only the CLI host prepares recipes. The cached gameplay image can dispatch
/// title TLS callbacks before the runtime bootstrap gets control.
fn host_catalog(image: &Path, native_context: bool) -> Result<PathBuf> {
    let invalid = End::Error("invalid_context");
    let name = image.file_name().ok_or(invalid)?.to_string_lossy();
    if native_context
        || name
            .to_ascii_lowercase()
            .starts_with("game_scarlett_native_")
    {
        return Err(invalid);
    }
    Ok(image.with_file_name("prepare.recipes"))
}

fn portable(path: Option<&Path>, sibling: &Path) -> Result<Option<Catalog>> {
    let bad = End::Error("invalid_catalog");
    let file = match path {
        Some(file) if file.is_absolute() => file,
        Some(_) => return Err(bad),
        None => {
            if !sibling.try_exists().map_err(|_| bad)? {
                return Ok(None);
            }
            sibling
        }
    };
    Catalog::read(file).map(Some).map_err(|_| bad)
}

fn local(dir: &Path) -> Result<Option<(Catalog, Sources)>> {
    let partial = End::Partial("incomplete_catalog");
    let list = dir
        .join("created-pipelines.bin")
        .try_exists()
        .map_err(|_| partial)?;
    let store = dir
        .join("created-shaders.bin")
        .try_exists()
        .map_err(|_| partial)?;
    match (list, store) {
        (false, false) => Ok(None),
        (true, true) => Catalog::from_created(dir).map(Some).map_err(|_| partial),
        _ => Err(partial),
    }
}

fn discover(
    root: &Path,
    recipes: Option<&Catalog>,
    plan: &mut Plan,
    session: &mut Session<impl Write>,
) -> Result<()> {
    let wanted: HashSet<_> = recipes
        .into_iter()
        .flat_map(|c| c.shaders().map(|(_, hash)| hash))
        .collect();
    let mut found = Sources::new();
    let mut unlisted = Sources::new();
    let mut unique_seen = HashSet::new();
    let mut count = 0;
    session.advance("scan", 0, wanted.len())?;
    let report = pegasus_game::prepare_sources::visit(root, |bytes| {
        let total_hint = wanted.len().max(count);
        if session.advance("scan", count, total_hint).is_err() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let hash = *blake3::hash(bytes).as_bytes();
        if !unique_seen.insert(hash) {
            return Ok(());
        }
        if recipes.is_some() {
            if wanted.contains(&hash) {
                plan.note_discovered_container(hash, bytes, true);
                found.insert(hash, bytes.to_vec());
            } else {
                // Pass 29C-2: NEVER discard unlisted archive/EXE shaders (`6,811` gap);
                // stage them for full `25,899`-shader `PGSP01` offline pre-translation.
                unlisted.insert(hash, bytes.to_vec());
            }
            count = found.len() + unlisted.len();
        } else {
            plan.include_unlisted(bytes);
            count = plan.census().total_unique();
        }
        Ok(())
    })
    .map_err(|_| {
        if session.cancelled {
            End::Cancelled
        } else {
            End::Error("scan_failed")
        }
    })?;
    session.advance("scan", count, wanted.len().max(count))?;
    if let Some(catalog) = recipes {
        let complete = plan.include(catalog, &found, || session.poll(session.progress))?;
        if found.len() != wanted.len() {
            return Err(End::Partial("missing_shaders"));
        }
        if !complete || plan.recipe_shader_count() != wanted.len() {
            return Err(End::Partial("incomplete_catalog"));
        }
        // Replay all discovered unlisted containers into `plan` after recipe validation
        // so all `25,899` install shaders are accounted for and packed into `PGSP01`.
        for bytes in unlisted.values() {
            plan.include_unlisted(bytes);
        }
        let census = plan.census();
        eprintln!(
            "Prepare discovery census: total={} (CS={} MS={} PS={} VS={} GS={}) recipes={} unlisted_translatable={} unlisted_unsupported={}",
            census.total_unique(),
            census.compute,
            census.mesh,
            census.pixel,
            census.vertex,
            census.geometry,
            census.recipe_matched,
            census.unlisted_translatable,
            census.unlisted_unsupported,
        );
    }
    if report.rejected != 0 {
        return Err(End::Partial("scan_rejected"));
    }
    Ok(())
}

// Use Run's title ID and profile precedence, reading settings without creating
// data directories, mapping a PE, binding HLE modules or mounting the title.
fn configure(root: &Path, config: &Config, options: &Options) -> Result<()> {
    let xml = fs::read_to_string(root.join("MicrosoftGame.config")).unwrap_or_default();
    let mut title = pegasus_hle::runtime::Title::from_manifest(&xml);
    title.storage = config.data_dir.join(format!("{:08X}/storage", title.id));
    let settings = title.settings_file();
    let console = crate::run::select_console_profile(options.console, &settings);
    pegasus_hle::modules::d3d12x::shader_replace::load_overrides()
        .map_err(|_| End::Error("overrides_failed"))?;
    pegasus_hle::console::set(console);

    let cache = End::Error("cache_unavailable");
    config.cache_subdir("pipelines").map_err(|_| cache)?;
    let shaders = config.cache_subdir("shaders").map_err(|_| cache)?;
    pegasus_hle::modules::d3d12x::use_shader_cache(shaders);
    Ok(())
}

/// A shared Run handle can coexist with other Run handles. Prepare must
/// obtain exclusive access. The marker's existence never implies ownership:
/// Windows releases the handle even on a killed process. No delete sharing.
fn cache_access(dir: &Path, exclusive: bool) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ_WRITE: u32 = 3;
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(if exclusive { 0 } else { FILE_SHARE_READ_WRITE })
        .open(dir.join(".pegasus-cache.lock"))
}

pub(crate) fn native_cache_env(root: &Path) -> io::Result<(&'static str, PathBuf)> {
    // CreateProcessW switches to the title directory. Resolve the override in
    // the launcher before taking the first lock, then inherit the same root.
    Ok(("PEGASUS_CACHE_DIR", std::path::absolute(root)?))
}

pub(crate) fn run_access(config: &Config) -> anyhow::Result<fs::File> {
    use anyhow::Context;
    cache_access(&config.cache_subdir("pipelines")?, false)
        .context("Pipeline cache unavailable. Close Prepare Game before starting the title.")
}

fn prepare(options: &Options, session: &mut Session<impl Write>) -> Result<()> {
    session.advance("validate", 0, 0)?;
    let image = std::env::current_exe().map_err(|_| End::Error("invalid_context"))?;
    let sibling = host_catalog(
        &image,
        std::env::var_os(crate::run::ENV_NATIVE_GAME_EXE).is_some(),
    )?;
    if options.check && !pegasus_gpu::pipeline::prepare::disable_device_for_check() {
        return Err(End::Error("unexpected_device"));
    }
    let root = install(&options.exe, session)?;
    let config = Config::load().map_err(|_| End::Error("cache_unavailable"))?;
    let catalog = portable(options.catalog.as_deref(), &sibling)?;
    if !options.check {
        let _ = writeln!(
            io::stderr(),
            "prepare host pid={} image={} catalog={} (offline cache only, gameplay warms its own pipelines)",
            std::process::id(),
            image.file_name().unwrap_or_default().to_string_lossy(),
            if catalog.is_some() {
                "loaded"
            } else {
                "absent"
            },
        );
    }
    // Graphics state replay can query adapter format support. Configure
    // caches and the requested console before replay. A check has no writes.
    let _access = if options.check {
        None
    } else {
        let dir = config
            .cache_subdir("pipelines")
            .map_err(|_| End::Error("cache_unavailable"))?;
        let file = cache_access(&dir, true).map_err(|err| match err.raw_os_error() {
            Some(32) => End::Error("busy"), // ERROR_SHARING_VIOLATION
            _ => End::Error("cache_unavailable"),
        })?;
        configure(&root, &config, options)?;
        pegasus_gpu::pipeline::prepare::open_device()?;
        Some(file)
    };
    let mut plan = Plan::default();
    let mut incomplete = None;
    if let Some(ref recipes) = catalog {
        match discover(&root, Some(recipes), &mut plan, session) {
            Err(end @ End::Partial(_)) => incomplete = Some(end),
            other => other?,
        }
    }
    match local(&config.cache_dir.join("pipelines")) {
        Ok(Some((local, sources))) => {
            if !plan.include(&local, &sources, || session.poll(session.progress))? {
                incomplete = Some(End::Partial("incomplete_catalog"));
            }
            if catalog.is_none() {
                incomplete.get_or_insert(End::Partial("local_only"));
            }
        }
        Ok(None) if catalog.is_none() => {
            discover(&root, None, &mut plan, session)?;
            incomplete = Some(End::Partial("no_catalog"));
        }
        Ok(None) => (),
        Err(end) => incomplete = Some(end),
    }
    let (shaders, pipelines) = plan.counts();
    if shaders == 0 {
        return Err(incomplete.unwrap_or(End::Partial("no_shaders")));
    }
    if options.check {
        session.advance("shaders", shaders, shaders)?;
        session.advance("pipelines", pipelines, pipelines)?;
        return Err(incomplete.unwrap_or(End::Checked));
    }
    if options.smoke {
        if let Some(end) = incomplete {
            return Err(end);
        }
        plan = plan.smoke_sample();
        incomplete = Some(End::Partial("smoke_only"));
    }
    if !options.check {
        let attempts = pegasus_gpu::pipeline::prepare::inspect_attempts_journal(
            &config.cache_dir.join("pipelines"),
        );
        if !attempts.quarantined.is_empty() || !attempts.suspects.is_empty() {
            let _ = writeln!(
                io::stderr(),
                "prepare crash-bisect journal: quarantined={} suspects={}",
                attempts.quarantined.len(),
                attempts.suspects.len(),
            );
        }
    }
    session.advance("shaders", 0, plan.counts().0)?;
    plan.build(options.jobs.map(usize::from), &mut |progress| {
        session.poll(progress)
    })?;
    if !session.poll(session.progress) {
        return Err(End::Cancelled);
    }
    match incomplete {
        Some(end) => Err(end),
        None if pipelines == 0 => Err(End::Partial("no_catalog")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn protocol(lines: &[u8]) -> Session<Vec<u8>> {
        let (tx, rx) = mpsc::sync_channel(16);
        controls(lines, tx);
        Session {
            output: Vec::new(),
            controls: rx,
            progress: Progress::default(),
            sent: None,
            cancelled: false,
        }
    }

    #[test]
    fn prepare_protocol_pauses_resumes_and_cancels_without_a_ready_event() {
        let mut s = protocol(b"pause\r\nunknown\nresume\ncancel\nresume\n");
        assert_eq!(s.advance("scan", 3, 7), Err(End::Cancelled));
        assert_eq!(s.finish(End::Cancelled), 4);
        assert_eq!(
            String::from_utf8(s.output).unwrap(),
            "PEGASUS_PREPARE_V1 running scan 3 7 0 ok\nPEGASUS_PREPARE_V1 paused scan 3 7 0 ok\nPEGASUS_PREPARE_V1 running scan 3 7 0 ok\nPEGASUS_PREPARE_V1 cancelled scan 3 7 0 cancelled\n"
        );
        assert_eq!(
            protocol(b"pause\n").advance("validate", 0, 0),
            Err(End::Cancelled)
        );
    }

    #[test]
    fn prepare_failure_and_check_never_report_complete() {
        for (end, code, expected) in [
            (End::from(Failure::Write), 1, "error"),
            (End::from(Failure::Excluded), 3, "partial"),
            (End::from(Failure::Build), 3, "partial"),
            (End::Checked, 0, "checked"),
            (End::Partial("smoke_only"), 3, "partial"),
        ] {
            let mut s = protocol(b"");
            s.advance("flush", 2, 2).unwrap();
            assert_eq!(s.finish(end), code);
            let lines = String::from_utf8(s.output).unwrap();
            let words: Vec<_> = lines.lines().last().unwrap().split_whitespace().collect();
            assert_eq!(words.len(), 7);
            assert_eq!(words[1], expected);
            assert_ne!(words[1], "complete");
        }
    }

    #[test]
    fn prepare_only_uses_host_catalog_outside_native_gameplay() {
        let host = Path::new(r"C:\lab\bin\pegasus.exe");
        let native = Path::new(r"C:\lab\cache\native\game_scarlett_native_0123456789abcdef.exe");
        assert_eq!(
            host_catalog(host, false).unwrap(),
            Path::new(r"C:\lab\bin\prepare.recipes")
        );
        for (image, context) in [(native, true), (native, false), (host, true)] {
            assert_eq!(
                host_catalog(image, context),
                Err(End::Error("invalid_context"))
            );
        }
    }

    #[test]
    fn prepare_requires_a_known_install_and_rejects_execution_flags() {
        #[derive(clap::Parser)]
        struct PrepareProbeCli {
            #[command(flatten)]
            opts: Options,
        }

        let mut s = protocol(b"");
        assert_eq!(
            install(Path::new("game_scarlett_master.exe"), &mut s),
            Err(End::Error("invalid_install"))
        );
        for bad in ["--execute", "--jobs=0", "--jobs=65", "--smoke"] {
            assert!(PrepareProbeCli::try_parse_from(["prepare", "title.exe", bad]).is_err());
        }
        for profile in ["series-x", "series-s", "ps5-pro"] {
            let cli = PrepareProbeCli::try_parse_from([
                "prepare",
                "title.exe",
                "--console",
                profile,
                "--check",
            ])
            .unwrap();
            assert!(matches!(
                cli.opts,
                Options {
                    check: true,
                    console: Some(_),
                    ..
                }
            ));
        }
    }

    #[test]
    fn prepare_native_relative_cache_blocks_prepare_under_both_launch_locks() {
        let relative = PathBuf::from(format!("prepare-native-{}", std::process::id()));
        let cwd = std::env::current_dir().unwrap();
        let parent = cwd.join(&relative);
        let child_cwd = cwd.join("different title directory");
        let (key, exported) = native_cache_env(&relative).unwrap();
        assert_eq!(key, "PEGASUS_CACHE_DIR");
        assert_eq!(exported, parent);
        let child = child_cwd.join(&exported);
        assert_eq!(child, parent);

        // Use the real lock primitive against disposable directories, without
        // changing this test process's environment or working directory.
        fs::create_dir(&parent).unwrap();
        let dir = parent.join("pipelines");
        fs::create_dir(&dir).unwrap();
        let launch = cache_access(&dir, false).unwrap();
        assert_eq!(
            cache_access(&dir, true).unwrap_err().raw_os_error(),
            Some(32)
        );
        let boot = cache_access(&child.join("pipelines"), false).unwrap();
        drop(launch);
        assert_eq!(
            cache_access(&dir, true).unwrap_err().raw_os_error(),
            Some(32)
        );
        drop(boot);
        let owner = cache_access(&dir, true).unwrap();
        for root in [&parent, &child] {
            assert_eq!(
                cache_access(&root.join("pipelines"), false)
                    .unwrap_err()
                    .raw_os_error(),
                Some(32)
            );
        }
        drop(owner);
        fs::remove_file(dir.join(".pegasus-cache.lock")).unwrap();
        fs::remove_dir(dir).unwrap();
        fs::remove_dir(parent).unwrap();
    }

    #[test]
    fn prepare_lock_is_exclusive_per_cache_and_released_on_close() {
        let root = std::env::temp_dir().join(format!("prepare-access-{}", std::process::id()));
        let other = root.join("other");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&other).unwrap();
        let first = cache_access(&root, false).unwrap();
        let second = cache_access(&root, false).unwrap();
        assert_eq!(
            cache_access(&root, true).unwrap_err().raw_os_error(),
            Some(32)
        );
        drop((first, second));
        let owner = cache_access(&root, true).unwrap();
        assert!(cache_access(&root, true).is_err());
        assert!(cache_access(&root, false).is_err());
        drop(cache_access(&other, true).unwrap());
        drop(owner);
        drop(cache_access(&root, false).unwrap());
        for folder in [other, root] {
            fs::remove_file(folder.join(".pegasus-cache.lock")).unwrap();
            fs::remove_dir(folder).unwrap();
        }
    }

    #[test]
    fn prepare_never_repairs_or_truncates_a_partial_created_pair() {
        let root = std::env::temp_dir().join(format!("prepare-pair-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let path = root.join("created-pipelines.bin");
        assert!(local(&root).unwrap().is_none());
        fs::write(&path, b"cut").unwrap();
        assert!(matches!(
            local(&root),
            Err(End::Partial("incomplete_catalog"))
        ));
        assert!(matches!(
            portable(Some(&path), &root.join("prepare.recipes")),
            Err(End::Error("invalid_catalog"))
        ));
        assert_eq!(fs::read(&path).unwrap(), b"cut");
        fs::remove_file(path).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn prepare_discover_retains_all_sgd5_and_exe_containers_for_pgsp_census() {
        let root = std::env::temp_dir().join(format!("prepare-sgd5-census-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let make_dxbc = |shader_kind: u16, tag: u32| {
            let mut data = vec![0u8; 72];
            data[..4].copy_from_slice(b"DXBC");
            data[4..8].copy_from_slice(&tag.to_le_bytes());
            let set =
                |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
            set(&mut data, 20, 1);
            set(&mut data, 24, 72);
            set(&mut data, 28, 1);
            set(&mut data, 32, 36);
            data[36..40].copy_from_slice(b"DXIL");
            set(&mut data, 40, 28);
            set(&mut data, 44, (u32::from(shader_kind) << 16) | 0x66);
            set(&mut data, 48, 7);
            data[52..56].copy_from_slice(b"DXIL");
            set(&mut data, 60, 16);
            set(&mut data, 64, 4);
            data
        };
        let pack_sgd5 = |payload: &[u8]| {
            let len = u16::try_from(payload.len()).unwrap();
            let frame_len = u32::from(len) + 17;
            let mut out = vec![0, 0x32];
            for w in [frame_len, 0x000D_DCE7, frame_len, u32::from(len)] {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out.push(1);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(payload);
            out
        };

        // Two SGD5 bundles containing PS, VS, MS, CS, and GS (plus a duplicate),
        // and one raw DXBC container inside the executable.
        let mut archive = b"9FPRSGD5".to_vec();
        let ps = make_dxbc(0, 1);
        let vs = make_dxbc(1, 2);
        let gs = make_dxbc(2, 3);
        let cs = make_dxbc(5, 4);
        let ms = make_dxbc(13, 5);
        for blob in [&ps, &vs, &gs, &cs, &ms, &ps] {
            archive.extend_from_slice(&pack_sgd5(blob));
        }
        fs::write(root.join("shaders.rpf"), &archive).unwrap();

        let mut exe = b"MZ".to_vec();
        exe.resize(64, 0);
        exe.extend_from_slice(&make_dxbc(0, 99));
        fs::write(root.join("game_scarlett_master.exe"), &exe).unwrap();

        let mut plan = Plan::default();
        let mut session = protocol(b"");
        discover(&root, None, &mut plan, &mut session).unwrap();
        let census = plan.census();
        assert_eq!(census.total_unique(), 6);
        assert_eq!(census.pixel, 2);
        assert_eq!(census.vertex, 1);
        assert_eq!(census.geometry, 1);
        assert_eq!(census.compute, 1);
        assert_eq!(census.mesh, 1);

        let _ = fs::remove_dir_all(&root);
    }
}
