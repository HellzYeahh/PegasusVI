//! Content-addressed filesystem store with per-key concurrency coalescing and
//! crash-safe atomic publishing.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use anyhow::Context as _;

use crate::Converter;

/// Deterministic BLAKE3 content key for one `(converter id, version, payload)` tuple.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    /// Formats the 32-byte digest as a 64-character lowercase hexadecimal string.
    pub fn to_hex(&self) -> String {
        self.0.to_hex().as_str().to_owned()
    }

    /// Derives the stable on-disk key for `converter` applied to `input`.
    ///
    /// Wire format is fixed as `id_utf8 || 0x00 || version_u32_le || input` so
    /// existing warm shader and asset caches remain bit-for-bit compatible.
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let digest = derive_key_digest(converter.id(), converter.version(), input);
        Self(digest)
    }
}

fn derive_key_digest(id: &str, version: u32, payload: &[u8]) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(id.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(&version.to_le_bytes());
    hasher.update(payload);
    hasher.finalize()
}

/// Two-level fan-out content-addressed cache directory (`<root>/<aa>/<bb...>`).
#[derive(Clone, Debug)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    /// Computes the bucketed artifact path `<root>/<hex[0..2]>/<hex[2..]>`.
    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        let (bucket, leaf) = hex.split_at(2);
        self.root.join(bucket).join(leaf)
    }

    /// Opens or creates a cache rooted at `root`, rejecting paths inside a source tree.
    pub fn open(root: impl Into<PathBuf>) -> anyhow::Result<Self> {
        let root_dir = root.into();
        pegasus_core::ensure_outside_repo(&root_dir)?;
        fs::create_dir_all(&root_dir)
            .with_context(|| format!("failed to initialize cache root {}", root_dir.display()))?;
        Ok(Self { root: root_dir })
    }

    /// Returns the cached artifact path for `input`, running `converter` at most
    /// once across concurrent callers when missing.
    pub fn get_or_convert(
        &self,
        converter: &dyn Converter,
        input: &[u8],
    ) -> anyhow::Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let dest_path = self.path_for(&key);

        let present = {
            let _probe = pegasus_tracy::zone!("pipeline cache probe");
            dest_path.is_file()
        };
        if present {
            tracing::trace!(
                converter = converter.id(),
                digest = %key.to_hex(),
                "pipeline cache hit"
            );
            return Ok(dest_path);
        }

        let lease = KeyGateTable::checkout(&dest_path);
        let _exclusive_guard = lease.acquire();
        if dest_path.is_file() {
            return Ok(dest_path);
        }

        let produced = converter.convert(input).with_context(|| {
            format!(
                "conversion failed for {} rev {}",
                converter.id(),
                converter.version()
            )
        })?;

        let _commit = pegasus_tracy::zone!("pipeline cache commit");
        let bucket_dir = dest_path
            .parent()
            .expect("content-addressed path always has a bucket directory");
        fs::create_dir_all(bucket_dir)?;
        StagedPublish::write_and_promote(bucket_dir, &dest_path, &produced)?;
        Ok(dest_path)
    }
}

/// Process-wide map of per-destination mutexes so concurrent misses for the
/// same key coalesce while independent keys proceed in parallel.
struct KeyGateTable {
    entries: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
}

impl KeyGateTable {
    fn instance() -> &'static Self {
        static TABLE: OnceLock<KeyGateTable> = OnceLock::new();
        TABLE.get_or_init(|| Self {
            entries: Mutex::new(HashMap::new()),
        })
    }

    fn checkout(dest: &Path) -> KeyGateLease {
        let mut map = Self::instance()
            .entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let gate = map
            .entry(dest.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        KeyGateLease {
            dest: dest.to_path_buf(),
            gate: Some(gate),
        }
    }

    #[cfg(test)]
    fn has_active_entry(dest: &Path) -> bool {
        Self::instance()
            .entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .contains_key(dest)
    }
}

struct KeyGateLease {
    dest: PathBuf,
    gate: Option<Arc<Mutex<()>>>,
}

impl KeyGateLease {
    fn acquire(&self) -> MutexGuard<'_, ()> {
        self.gate
            .as_ref()
            .expect("lease retains gate Arc until drop")
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

impl Drop for KeyGateLease {
    fn drop(&mut self) {
        let mut map = KeyGateTable::instance()
            .entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        drop(self.gate.take());
        if map
            .get(&self.dest)
            .is_some_and(|arc| Arc::strong_count(arc) == 1)
        {
            map.remove(&self.dest);
        }
    }
}

static STAGE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn allocate_stage_path(dir: &Path) -> PathBuf {
    let ticket = STAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".pegasus-stage-{}-{ticket}", std::process::id()))
}

/// RAII temporary file guard that deletes the uncommitted staging file on drop.
struct StagedPublish {
    temp_path: PathBuf,
    promoted: bool,
}

impl StagedPublish {
    fn create_exclusive(dir: &Path) -> io::Result<(Self, File)> {
        loop {
            let candidate = allocate_stage_path(dir);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    return Ok((
                        Self {
                            temp_path: candidate,
                            promoted: false,
                        },
                        file,
                    ));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn write_and_promote(dir: &Path, target: &Path, bytes: &[u8]) -> io::Result<()> {
        let (mut guard, mut file) = Self::create_exclusive(dir)?;
        file.write_all(bytes)?;
        drop(file);
        fs::rename(&guard.temp_path, target)?;
        guard.promoted = true;
        Ok(())
    }
}

impl Drop for StagedPublish {
    fn drop(&mut self) {
        if self.promoted {
            return;
        }
        let _ = fs::remove_file(&self.temp_path);
    }
}

// Unit coverage for BLAKE3 cache key wire compatibility, coalescing, and atomic publish.
#[cfg(test)]
mod cache_unit_tests {
    use std::sync::{self, atomic};
    use std::time::Duration;

    use super::{Cache, CacheKey, KeyGateTable, STAGE_COUNTER, allocate_stage_path};
    use crate::Converter;

    struct TempStore {
        store: Cache,
    }

    impl TempStore {
        fn fresh() -> Self {
            let root = allocate_stage_path(&std::env::temp_dir());
            std::fs::create_dir_all(&root).expect("create temp store dir");
            Self {
                store: Cache { root },
            }
        }
    }

    impl Drop for TempStore {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.store.root);
        }
    }

    struct FnConverter<F> {
        id: &'static str,
        rev: u32,
        body: F,
    }

    impl<F: Fn(&[u8]) -> anyhow::Result<Vec<u8>> + Send + Sync> Converter for FnConverter<F> {
        fn id(&self) -> &'static str {
            self.id
        }

        fn version(&self) -> u32 {
            self.rev
        }

        fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
            (self.body)(input)
        }
    }

    #[test]
    fn cache_key_matches_bit_exact_blake3_wire_format_and_fanout() {
        let conv = FnConverter {
            id: "shader.dxil",
            rev: 4,
            body: |b: &[u8]| Ok(b.to_vec()),
        };
        let payload = b"pegasus-shader-test";
        let key = CacheKey::new(&conv, payload);

        let mut expected_hasher = blake3::Hasher::new();
        expected_hasher.update(b"shader.dxil");
        expected_hasher.update(&[0u8]);
        expected_hasher.update(&4u32.to_le_bytes());
        expected_hasher.update(payload);
        let expected_hex = expected_hasher.finalize().to_hex().to_string();

        assert_eq!(key.to_hex(), expected_hex);
        let store = TempStore::fresh();
        let path = store.store.path_for(&key);
        assert_eq!(
            path,
            store
                .store
                .root
                .join(&expected_hex[..2])
                .join(&expected_hex[2..])
        );
    }

    #[test]
    fn coalesces_concurrent_misses_to_single_execution() {
        const WORKERS: usize = 12;
        let sandbox = TempStore::fresh();
        let start_barrier = sync::Barrier::new(WORKERS);
        let runs = atomic::AtomicUsize::new(0);
        let conv = FnConverter {
            id: "pegasus.cache.unit",
            rev: 1,
            body: |bytes: &[u8]| {
                runs.fetch_add(1, atomic::Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(40));
                Ok(bytes.iter().map(|b| b ^ 0x5A).collect())
            },
        };

        let expected: Vec<u8> = b"payload".iter().map(|b| b ^ 0x5A).collect();
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let store = &sandbox.store;
                let conv_ref = &conv;
                let barrier = &start_barrier;
                let expected_ref = &expected;
                scope.spawn(move || {
                    barrier.wait();
                    let path = store.get_or_convert(conv_ref, b"payload").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), *expected_ref);
                });
            }
        });

        let cached = sandbox.store.get_or_convert(&conv, b"payload").unwrap();
        assert_eq!(std::fs::read(&cached).unwrap(), expected);
        assert_eq!(runs.load(atomic::Ordering::Relaxed), 1);
        assert!(!KeyGateTable::has_active_entry(&cached));
    }

    #[test]
    fn distinct_keys_execute_concurrently() {
        let sandbox = TempStore::fresh();
        let rendezvous = (sync::Mutex::new(0usize), sync::Condvar::new());
        let conv = FnConverter {
            id: "pegasus.cache.unit",
            rev: 1,
            body: |bytes: &[u8]| {
                let (lock, cv) = &rendezvous;
                let mut count = lock.lock().unwrap();
                *count += 1;
                cv.notify_all();
                let (_guard, timeout) = cv
                    .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "distinct cache keys must convert in parallel"
                );
                Ok(bytes.to_vec())
            },
        };

        std::thread::scope(|scope| {
            for input in [b"alpha".as_slice(), b"beta".as_slice()] {
                let store = &sandbox.store;
                let conv_ref = &conv;
                scope.spawn(move || {
                    let path = store.get_or_convert(conv_ref, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    #[test]
    fn skips_preexisting_staging_collisions() {
        let sandbox = TempStore::fresh();
        let conv = FnConverter {
            id: "pegasus.cache.unit",
            rev: 1,
            body: |bytes: &[u8]| Ok(bytes.to_vec()),
        };
        let target = sandbox
            .store
            .path_for(&CacheKey::new(&conv, b"collision-test"));
        let bucket = target.parent().unwrap();
        std::fs::create_dir_all(bucket).unwrap();

        let seq_base = STAGE_COUNTER.load(atomic::Ordering::Relaxed);
        let pid = std::process::id();
        for delta in 0..64u64 {
            let stale = bucket.join(format!(".pegasus-stage-{pid}-{}", seq_base + delta));
            std::fs::write(&stale, b"stale").unwrap();
        }

        let committed = sandbox
            .store
            .get_or_convert(&conv, b"collision-test")
            .expect("must skip occupied stage names and commit");
        assert_eq!(std::fs::read(&committed).unwrap(), b"collision-test");
    }

    #[test]
    fn transient_error_leaves_slot_retryable() {
        let sandbox = TempStore::fresh();
        let tries = atomic::AtomicUsize::new(0);
        let conv = FnConverter {
            id: "pegasus.cache.unit",
            rev: 1,
            body: |bytes: &[u8]| {
                if tries.fetch_add(1, atomic::Ordering::Relaxed) == 0 {
                    anyhow::bail!("simulated first-attempt failure");
                }
                Ok(bytes.to_vec())
            },
        };

        assert!(sandbox.store.get_or_convert(&conv, b"retry-key").is_err());
        let ok = sandbox.store.get_or_convert(&conv, b"retry-key").unwrap();
        assert_eq!(std::fs::read(&ok).unwrap(), b"retry-key");
        assert!(!KeyGateTable::has_active_entry(&ok));
    }
}
