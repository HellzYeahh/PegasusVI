//! Atomic cache management and runtime companion staging for native PE64 images.
//!
//! Emits `<cache_dir>\native\game_scarlett_native_<sha256_16>.exe` alongside a
//! lightweight `.meta` verification stamp and stages `pegasus_runtime.dll` and
//! `D3D12\D3D12Core.dll` (+ `d3d12SDKLayers.dll` when present) via atomic
//! independent file copies (never NTFS hardlinks, so mutating or syncing
//! `<cache_dir>\native\` can never alias or clobber `<bin_dir>\` binaries).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::builder::{
    AGILITY_SDK_VERSION, BUILDER_SCHEMA_VERSION, RUNTIME_DLL_NAME, build_native_pe,
};
use crate::sha256;

/// Result of preparing or validating the cached native PE64 executable.
#[derive(Clone, Debug)]
pub struct CachedNativePe {
    pub native_exe_path: PathBuf,
    pub native_dir: PathBuf,
    pub source_sha256: String,
    pub source_blake3: String,
    pub cache_hit: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheMeta {
    schema_version: u32,
    agility_sdk_version: u32,
    source_size: u64,
    source_sha256: String,
    source_blake3: String,
    output_size: u64,
}

impl CacheMeta {
    fn format(&self) -> String {
        format!(
            "schema_version={}\nagility_sdk_version={}\nsource_size={}\nsource_sha256={}\nsource_blake3={}\noutput_size={}\n",
            self.schema_version,
            self.agility_sdk_version,
            self.source_size,
            self.source_sha256,
            self.source_blake3,
            self.output_size
        )
    }

    fn parse(text: &str) -> Option<Self> {
        let mut schema_version = None;
        let mut agility_sdk_version = None;
        let mut source_size = None;
        let mut source_sha256 = None;
        let mut source_blake3 = None;
        let mut output_size = None;
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k.trim() {
                "schema_version" => schema_version = v.trim().parse().ok(),
                "agility_sdk_version" => agility_sdk_version = v.trim().parse().ok(),
                "source_size" => source_size = v.trim().parse().ok(),
                "source_sha256" => source_sha256 = Some(v.trim().to_owned()),
                "source_blake3" => source_blake3 = Some(v.trim().to_owned()),
                "output_size" => output_size = v.trim().parse().ok(),
                _ => {}
            }
        }
        Some(Self {
            schema_version: schema_version?,
            agility_sdk_version: agility_sdk_version?,
            source_size: source_size?,
            source_sha256: source_sha256?,
            source_blake3: source_blake3?,
            output_size: output_size?,
        })
    }
}

/// Ensures the cached native PE executable for `orig_exe` exists and is up to date
/// inside `<cache_dir>\native\`, strictly reading `orig_exe` read-only and never
/// modifying files inside the game directory.
pub fn ensure_cached_native_pe(
    orig_exe: &Path,
    cache_dir: &Path,
    bin_dir: &Path,
) -> Result<CachedNativePe> {
    Ok(prepare_native_launch(orig_exe, cache_dir, bin_dir)?.cached)
}

/// Keep the staged companions pinned until the child exits. CreateProcessW
/// can return before imports resolve, and Agility may be loaded much later.
#[must_use = "keep the launch alive until the native child exits"]
pub struct NativeLaunch {
    pub cached: CachedNativePe,
    _companions: Vec<fs::File>,
}

pub fn prepare_native_launch(
    orig_exe: &Path,
    cache_dir: &Path,
    bin_dir: &Path,
) -> Result<NativeLaunch> {
    pegasus_core::ensure_outside_repo(cache_dir)?;
    let native_dir = cache_dir.join("native");
    fs::create_dir_all(&native_dir)
        .with_context(|| format!("creating native PE cache dir {}", native_dir.display()))?;

    let raw_bytes = fs::read(orig_exe)
        .with_context(|| format!("reading source executable {}", orig_exe.display()))?;
    let source_size = raw_bytes.len() as u64;
    let source_sha256_bytes = sha256::digest(&raw_bytes);
    let source_sha256 = sha256::to_hex(&source_sha256_bytes);
    let source_blake3 = blake3::hash(&raw_bytes).to_hex().to_string();

    let exe_name = format!("game_scarlett_native_{}.exe", &source_sha256[..16]);
    let native_exe_path = native_dir.join(&exe_name);
    let meta_path = native_dir.join(format!("{exe_name}.meta"));

    let existing_valid = fs::read_to_string(&meta_path)
        .ok()
        .and_then(|s| CacheMeta::parse(&s))
        .is_some_and(|meta| {
            meta.schema_version == BUILDER_SCHEMA_VERSION
                && meta.agility_sdk_version == AGILITY_SDK_VERSION
                && meta.source_size == source_size
                && meta.source_sha256 == source_sha256
                && meta.source_blake3 == source_blake3
                && fs::metadata(&native_exe_path)
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() == meta.output_size)
        });

    let cache_hit = if existing_valid {
        true
    } else {
        let built = build_native_pe(&raw_bytes).with_context(|| {
            format!(
                "building clean-room native PE64 shim from {}",
                orig_exe.display()
            )
        })?;
        let output_size = built.bytes.len() as u64;
        write_atomic(&native_exe_path, &built.bytes)?;
        let meta = CacheMeta {
            schema_version: BUILDER_SCHEMA_VERSION,
            agility_sdk_version: AGILITY_SDK_VERSION,
            source_size,
            source_sha256: source_sha256.clone(),
            source_blake3: source_blake3.clone(),
            output_size,
        };
        write_atomic(&meta_path, meta.format().as_bytes())?;
        false
    };

    let companions = stage_for_launch(&native_dir, bin_dir)?;

    Ok(NativeLaunch {
        cached: CachedNativePe {
            native_exe_path,
            native_dir,
            source_sha256,
            source_blake3,
            cache_hit,
        },
        _companions: companions,
    })
}

/// Publish the runtime and available Agility DLLs as one recoverable set.
/// Preflight every change before replacing anything in the working set.
pub fn stage_native_runtime_dir(native_dir: &Path, bin_dir: &Path) -> Result<()> {
    stage_for_launch(native_dir, bin_dir).map(drop)
}

#[cfg(windows)]
fn acquire_staging_lock(native_dir: &Path) -> Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::time::{Duration, Instant};

    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    let path = native_dir.join(".stage.lock");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match fs::File::options()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
            .open(&path)
        {
            // A concurrent launcher may be publishing the same build. Wait
            // only for its short staging transaction, never for gameplay.
            Err(e)
                if matches!(e.raw_os_error(), Some(32 | 80 | 183)) && Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            result => return result.context("unable to acquire exclusive native staging access"),
        }
    }
}

fn stage_for_launch(native_dir: &Path, bin_dir: &Path) -> Result<Vec<fs::File>> {
    let runtime_src = bin_dir.join(RUNTIME_DLL_NAME);
    if !runtime_src.is_file() {
        bail!(
            "native PE runtime DLL not found at {}",
            runtime_src.display()
        );
    }

    // Concurrent Play launches share the pipeline lock. Only one may replace
    // native companions or restore its rollback copies at a time.
    #[cfg(windows)]
    let _staging = acquire_staging_lock(native_dir)?;
    let mut changes = Vec::with_capacity(3);
    let runtime = native_dir.join(RUNTIME_DLL_NAME);
    stage_dll(&mut changes, &runtime_src, runtime.clone())?;
    let d3d12_src_dir = bin_dir.join("D3D12");
    let d3d12_dst_dir = native_dir.join("D3D12");
    const AGILITY: [&str; 2] = ["D3D12Core.dll", "d3d12SDKLayers.dll"];
    if d3d12_src_dir.try_exists()? {
        fs::create_dir_all(&d3d12_dst_dir).with_context(|| {
            format!("creating Agility SDK directory {}", d3d12_dst_dir.display())
        })?;
        for name in AGILITY {
            let src = d3d12_src_dir.join(name);
            if src.try_exists()? {
                stage_dll(&mut changes, &src, d3d12_dst_dir.join(name))?;
            }
        }
    }
    // A missing optional DLL has no handle to pin. A launch holding the
    // runtime open also vetoes adding new companions to that same set.
    #[cfg(windows)]
    if changes.iter().any(|c| c.previous.is_none()) && runtime.try_exists()? {
        use std::os::windows::fs::OpenOptionsExt;
        const DELETE: u32 = 0x0001_0000;
        fs::File::options()
            .read(true)
            .access_mode(DELETE)
            .open(&runtime)
            .context("native runtime in use while adding Agility companions")?;
    }
    commit_dlls(changes)?;

    // Hand the verified set from the writer to shared readers without a
    // gap. Matching launches can still read, compare and load every DLL.
    let mut reader = fs::File::options();
    reader.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        reader.share_mode(1); // FILE_SHARE_READ, deny writes and replacement
    }
    let mut pins = vec![reader.open(&runtime).context("pinning native runtime")?];
    for name in AGILITY {
        let path = d3d12_dst_dir.join(name);
        if path.try_exists()? {
            pins.push(
                reader
                    .open(&path)
                    .with_context(|| format!("pinning {name}"))?,
            );
        }
    }

    // Debug symbols stay optional. Never advance them on a failed DLL update.
    let pdb = native_dir.join("pegasus_runtime.pdb");
    if let Ok(Some(mut pending)) = prepare_copy(&bin_dir.join("pegasus_runtime.pdb"), &pdb) {
        let _ = pending.install(&pdb);
    }
    Ok(pins)
}

/// Metadata alone cannot distinguish a legacy hardlink or a same-stamp rebuild.
fn prepare_copy(src: &Path, dst: &Path) -> Result<Option<TemporaryFile>> {
    use std::io::Seek;

    let mut options = fs::File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Reject an in-progress build or update instead of publishing a torn DLL.
        options.share_mode(1); // FILE_SHARE_READ
    }
    let mut source = options
        .open(src)
        .with_context(|| format!("opening runtime companion {}", src.display()))?;
    let meta = source.metadata()?;
    if let Ok(dm) = fs::symlink_metadata(dst)
        && dm.is_file()
        && dm.len() == meta.len()
        && let Ok(copy) = fs::File::open(dst)
        && single_link(&copy)
        && file_digest(copy)? == file_digest(&source)?
    {
        return Ok(None);
    }
    source.rewind()?;
    TemporaryFile::copy(dst, source)
        .map(Some)
        .with_context(|| format!("staging {} -> {}", src.display(), dst.display()))
}

struct Replacement {
    dest: PathBuf,
    pending: TemporaryFile,
    previous: Option<TemporaryFile>,
}

fn stage_dll(changes: &mut Vec<Replacement>, src: &Path, dest: PathBuf) -> Result<()> {
    let Some(pending) = prepare_copy(src, &dest)? else {
        return Ok(());
    };
    // The source handle is closed now, even if dest is a legacy hardlink.
    // Request delete access up front so a pinned DLL fails before the first
    // rename. Keep independent rollback bytes in case a later rename fails.
    let previous = match fs::symlink_metadata(&dest) {
        Ok(meta) => {
            if !meta.is_file() || meta.permissions().readonly() {
                bail!("cannot replace native companion {}", dest.display());
            }
            let mut options = fs::File::options();
            options.read(true);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                const GENERIC_READ: u32 = 0x8000_0000;
                const DELETE: u32 = 0x0001_0000;
                options.access_mode(GENERIC_READ | DELETE).share_mode(1);
            }
            let prior = options
                .open(&dest)
                .with_context(|| format!("preflighting native companion {}", dest.display()))?;
            Some(TemporaryFile::copy(&dest, prior)?)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    changes.push(Replacement {
        dest,
        pending,
        previous,
    });
    Ok(())
}

impl Replacement {
    fn restore(&mut self) -> Result<()> {
        match &mut self.previous {
            Some(previous) => {
                // A second external lock can even block rollback. Preserve
                // the last good bytes and report where to recover them.
                previous.cleanup = false;
                previous.install(&self.dest).with_context(|| {
                    format!("previous DLL retained at {}", previous.path.display())
                })
            }
            None => fs::remove_file(&self.dest)
                .with_context(|| format!("removing new companion {}", self.dest.display())),
        }
    }
}

fn commit_dlls(mut changes: Vec<Replacement>) -> Result<()> {
    for index in 0..changes.len() {
        let change = &mut changes[index];
        if let Err(mut error) = change.pending.install(&change.dest) {
            for prior in changes[..index].iter_mut().rev() {
                if let Err(rollback) = prior.restore() {
                    error = error.context(format!("native rollback failed: {rollback:#}"));
                }
            }
            return Err(error);
        }
    }
    Ok(())
}

fn file_digest(file: impl std::io::Read) -> std::io::Result<blake3::Hash> {
    Ok(blake3::Hasher::new().update_reader(file)?.finalize())
}

#[cfg(windows)]
fn single_link(file: &fs::File) -> bool {
    use std::os::windows::io::{AsRawHandle, RawHandle};
    // MetadataExt::number_of_links is still unstable. FileStandardInfo
    // reports the count on the same open handle we will use for comparison.
    #[repr(C)]
    #[derive(Default)]
    struct FileStandardInfo {
        allocation_size: i64,
        end_of_file: i64,
        number_of_links: u32,
        delete_pending: u8,
        directory: u8,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            handle: RawHandle,
            class: i32,
            info: *mut FileStandardInfo,
            len: u32,
        ) -> i32;
    }
    const FILE_STANDARD_INFO: i32 = 1;
    let mut info = FileStandardInfo::default();
    // SAFETY: file owns a live handle and the output matches FILE_STANDARD_INFO.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_STANDARD_INFO,
            &mut info,
            size_of::<FileStandardInfo>() as u32,
        )
    };
    ok != 0 && info.number_of_links == 1
}

#[cfg(unix)]
fn single_link(file: &fs::File) -> bool {
    use std::os::unix::fs::MetadataExt;
    file.metadata().is_ok_and(|m| m.nlink() == 1)
}

#[cfg(not(any(unix, windows)))]
fn single_link(_: &fs::File) -> bool {
    false
}

fn write_atomic(dest: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;
    TemporaryFile::write(dest, |out| Ok(out.write_all(data)?))?.install(dest)
}

/// A unique sibling owned until installed, discarded, or deliberately kept
/// for recovery. All error paths close the output handle before cleanup.
struct TemporaryFile {
    path: PathBuf,
    cleanup: bool,
}

impl TemporaryFile {
    fn write(dest: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = dest.with_added_extension(format!(
            "tmp.{}.{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut out = fs::File::create_new(&path)
            .with_context(|| format!("creating staged file {}", path.display()))?;
        let temp = Self {
            path,
            cleanup: true,
        };
        let result = write(&mut out).and_then(|()| Ok(out.sync_all()?));
        drop(out);
        result?;
        Ok(temp)
    }

    fn copy(dest: &Path, mut source: fs::File) -> Result<Self> {
        let meta = source.metadata()?;
        Self::write(dest, |out| {
            if std::io::copy(&mut source, out)? != meta.len() {
                bail!("runtime companion changed during staging");
            }
            if let Ok(stamp) = meta.modified() {
                out.set_modified(stamp)?;
            }
            Ok(())
        })
    }

    fn install(&mut self, dest: &Path) -> Result<()> {
        fs::rename(&self.path, dest)
            .with_context(|| format!("committing cached file {}", dest.display()))?;
        self.cleanup = false;
        Ok(())
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        if self.cleanup {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_runtime(test: impl FnOnce(&Path, &Path)) {
        let root = std::env::temp_dir().join(format!(
            "native-stage-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&root).unwrap();
        let bin = root.join("bin");
        let native = root.join("native");
        fs::create_dir(&bin).unwrap();
        fs::create_dir(&native).unwrap();
        fs::write(bin.join(RUNTIME_DLL_NAME), b"new").unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| test(&bin, &native)));
        fs::remove_dir_all(root).unwrap();
        if let Err(payload) = result {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn staging_detaches_legacy_hardlinks_before_a_cache_edit() {
        with_runtime(|bin, native| {
            let src = bin.join(RUNTIME_DLL_NAME);
            let dst = native.join(RUNTIME_DLL_NAME);
            fs::hard_link(&src, &dst).unwrap();
            stage_native_runtime_dir(native, bin).unwrap();
            fs::write(&dst, b"bad").unwrap();
            assert_eq!(fs::read(src).unwrap(), b"new");
        });
    }

    #[test]
    fn staging_replaces_different_bytes_with_identical_size_and_mtime() {
        with_runtime(|bin, native| {
            let src = bin.join(RUNTIME_DLL_NAME);
            let dst = native.join(RUNTIME_DLL_NAME);
            let stamp = fs::metadata(&src).unwrap().modified().unwrap();
            fs::write(&dst, b"old").unwrap();
            fs::File::options()
                .write(true)
                .open(&dst)
                .unwrap()
                .set_modified(stamp)
                .unwrap();
            assert_eq!(fs::metadata(&dst).unwrap().modified().unwrap(), stamp);
            stage_native_runtime_dir(native, bin).unwrap();
            assert_eq!(fs::read(dst).unwrap(), b"new");
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_refuses_a_source_still_being_written() {
        with_runtime(|bin, native| {
            let src = bin.join(RUNTIME_DLL_NAME);
            let dst = native.join(RUNTIME_DLL_NAME);
            fs::write(&dst, b"previous").unwrap();
            let _writer = fs::File::options().write(true).open(src).unwrap();
            assert!(stage_native_runtime_dir(native, bin).is_err());
            assert_eq!(fs::read(dst).unwrap(), b"previous");
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_reuses_a_verified_copy_while_another_reader_pins_it() {
        use std::os::windows::fs::OpenOptionsExt;
        with_runtime(|bin, native| {
            stage_native_runtime_dir(native, bin).unwrap();
            let dst = native.join(RUNTIME_DLL_NAME);
            let _reader = fs::File::options()
                .read(true)
                .share_mode(1)
                .open(&dst)
                .unwrap();
            stage_native_runtime_dir(native, bin).unwrap();
            assert_eq!(fs::read(dst).unwrap(), b"new");
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_launch_pins_exclude_other_builds_until_last_matching_launch_exits() {
        with_runtime(|bin, native| {
            let other = bin.join("other");
            fs::create_dir_all(other.join("D3D12")).unwrap();
            fs::create_dir(bin.join("D3D12")).unwrap();
            let names = [
                RUNTIME_DLL_NAME,
                "D3D12/D3D12Core.dll",
                "D3D12/d3d12SDKLayers.dll",
            ];
            for name in names {
                fs::write(bin.join(name), b"one").unwrap();
                fs::write(other.join(name), b"one").unwrap();
            }
            let first = stage_for_launch(native, bin).unwrap();
            assert!(!native.join(".stage.lock").exists());
            let second = stage_for_launch(native, &other).expect("matching installation");
            drop(first);
            for name in names {
                fs::write(other.join(name), b"two").unwrap();
                assert!(stage_native_runtime_dir(native, &other).is_err(), "{name}");
                assert!(fs::write(native.join(name), b"bad").is_err(), "{name}");
                assert_eq!(fs::read(native.join(name)).unwrap(), b"one");
                fs::write(other.join(name), b"one").unwrap();
            }
            drop(second);
            fs::write(other.join(RUNTIME_DLL_NAME), b"two").unwrap();
            stage_native_runtime_dir(native, &other).unwrap();
            assert_eq!(fs::read(native.join(RUNTIME_DLL_NAME)).unwrap(), b"two");
            assert!(!native.join(".stage.lock").exists());
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_launch_waits_for_a_matching_writer_to_finish() {
        use std::os::windows::fs::OpenOptionsExt;
        with_runtime(|bin, native| {
            let first = stage_for_launch(native, bin).unwrap();
            let busy = fs::File::options()
                .create_new(true)
                .write(true)
                .share_mode(0)
                .custom_flags(0x0400_0000) // FILE_FLAG_DELETE_ON_CLOSE
                .open(native.join(".stage.lock"))
                .unwrap();
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    drop(busy);
                });
                let _second =
                    stage_for_launch(native, bin).expect("matching writer released staging");
            });
            drop(first);
            assert!(!native.join(".stage.lock").exists());
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_launch_pins_also_guard_absent_agility_companions() {
        with_runtime(|bin, native| {
            let launch = stage_for_launch(native, bin).unwrap();
            fs::create_dir(bin.join("D3D12")).unwrap();
            let name = "D3D12/D3D12Core.dll";
            fs::write(bin.join(name), b"new core").unwrap();
            assert!(stage_native_runtime_dir(native, bin).is_err());
            assert!(!native.join(name).exists());
            drop(launch);
            stage_native_runtime_dir(native, bin).unwrap();
            assert_eq!(fs::read(native.join(name)).unwrap(), b"new core");
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_locked_agility_keeps_entire_previous_set_until_retry() {
        use std::os::windows::fs::OpenOptionsExt;
        with_runtime(|bin, native| {
            for dir in [bin, native] {
                fs::create_dir(dir.join("D3D12")).unwrap();
            }
            let companions = [
                RUNTIME_DLL_NAME,
                "pegasus_runtime.pdb",
                "D3D12/D3D12Core.dll",
                "D3D12/d3d12SDKLayers.dll",
            ];
            for name in companions {
                fs::write(bin.join(name), format!("new {name}")).unwrap();
                fs::write(native.join(name), format!("old {name}")).unwrap();
            }
            for locked in &companions[2..] {
                let _reader = fs::File::options()
                    .read(true)
                    .share_mode(1)
                    .open(native.join(locked))
                    .unwrap();
                assert!(stage_native_runtime_dir(native, bin).is_err());
                for name in companions {
                    assert_eq!(
                        fs::read_to_string(native.join(name)).unwrap(),
                        format!("old {name}")
                    );
                }
                assert_eq!(fs::read_dir(native).unwrap().count(), 3);
                assert_eq!(fs::read_dir(native.join("D3D12")).unwrap().count(), 2);
            }
            stage_native_runtime_dir(native, bin).unwrap();
            for name in companions {
                assert_eq!(
                    fs::read_to_string(native.join(name)).unwrap(),
                    format!("new {name}")
                );
            }
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_late_lock_rolls_back_replacements_and_removes_new_files() {
        use std::os::windows::fs::OpenOptionsExt;
        with_runtime(|bin, native| {
            let runtime = native.join(RUNTIME_DLL_NAME);
            let core = native.join("D3D12Core.dll");
            let layers = native.join("d3d12SDKLayers.dll");
            fs::write(&runtime, b"old runtime").unwrap();
            fs::write(&layers, b"old layers").unwrap();
            let mut changes = Vec::new();
            let src = bin.join(RUNTIME_DLL_NAME);
            for path in [&runtime, &core, &layers] {
                stage_dll(&mut changes, &src, path.clone()).unwrap();
            }
            assert_eq!(fs::read(&runtime).unwrap(), b"old runtime");
            assert!(!core.exists());
            // Pin the last target only after all preflights succeeded.
            let _pin = fs::File::options()
                .read(true)
                .share_mode(1)
                .open(&layers)
                .unwrap();
            assert!(commit_dlls(changes).is_err());
            assert_eq!(fs::read(&runtime).unwrap(), b"old runtime");
            assert!(!core.exists());
            assert_eq!(fs::read(&layers).unwrap(), b"old layers");
            assert_eq!(fs::read_dir(native).unwrap().count(), 2);
        });
    }

    #[cfg(windows)]
    #[test]
    fn staging_locked_destination_preserves_previous_copy_and_leaves_no_temp() {
        use std::os::windows::fs::OpenOptionsExt;
        with_runtime(|bin, native| {
            let dst = native.join(RUNTIME_DLL_NAME);
            fs::write(&dst, b"last good").unwrap();
            let _reader = fs::File::options()
                .read(true)
                .share_mode(1)
                .open(&dst)
                .unwrap();
            assert!(stage_native_runtime_dir(native, bin).is_err());
            assert_eq!(fs::read(&dst).unwrap(), b"last good");
            assert_eq!(fs::read_dir(native).unwrap().count(), 1);
        });
    }
}
