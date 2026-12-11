use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        pegasus_core::ensure_outside_repo(&root)?;
        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);

        let hit = {
            let _probe_span = pegasus_tracy::zone!("pipeline cache probe");
            path.is_file()
        };
        if hit {
            tracing::trace!(
                converter = converter.id(),
                digest = %key.to_hex(),
                "pipeline cache hit"
            );
            return Ok(path);
        }

        // Only cold misses contend on a per-destination gate so distinct keys run concurrently
        // and duplicate in-flight requests coalesce into a single conversion pass.
        let gate = InFlightRegistry::acquire(&path);
        let _exclusive = gate.lock_slot();
        if path.is_file() {
            return Ok(path);
        }

        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;

        let _commit_span = pegasus_tracy::zone!("pipeline cache commit");
        let dir = path.parent().expect("hashed path has a parent");
        fs::create_dir_all(dir)?;
        AtomicStagingFile::publish(dir, &path, &output)?;
        Ok(path)
    }
}

/// Per-target synchronization table preventing redundant concurrent conversions.
struct InFlightRegistry {
    slots: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
}

impl InFlightRegistry {
    fn global() -> &'static Self {
        static REGISTRY: OnceLock<InFlightRegistry> = OnceLock::new();
        REGISTRY.get_or_init(|| Self {
            slots: Mutex::new(HashMap::new()),
        })
    }

    fn acquire(target: &Path) -> SlotLease {
        let mut table = Self::global()
            .slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mutex = table
            .entry(target.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        SlotLease {
            target: target.to_path_buf(),
            mutex: Some(mutex),
        }
    }

    #[cfg(test)]
    fn contains(target: &Path) -> bool {
        Self::global()
            .slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(target)
    }
}

struct SlotLease {
    target: PathBuf,
    mutex: Option<Arc<Mutex<()>>>,
}

impl SlotLease {
    fn lock_slot(&self) -> std::sync::MutexGuard<'_, ()> {
        self.mutex
            .as_ref()
            .expect("slot lease holds mutex until drop")
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        let mut table = InFlightRegistry::global()
            .slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Drop the local Arc clone while holding the table lock so the last
        // exiting waiter deterministically observes strong_count == 1 and prunes it.
        let _ = self.mutex.take();
        let can_prune = table
            .get(&self.target)
            .is_some_and(|entry| Arc::strong_count(entry) == 1);
        if can_prune {
            table.remove(&self.target);
        }
    }
}

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_staging_path(parent: &Path) -> PathBuf {
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".pegasus-stage-{}-{seq}", std::process::id()))
}

/// RAII staging file that removes itself on drop unless explicitly promoted via rename.
struct AtomicStagingFile {
    staging_path: PathBuf,
    committed: bool,
}

impl AtomicStagingFile {
    fn create_unique(parent: &Path) -> io::Result<(Self, File)> {
        loop {
            let path = next_staging_path(parent);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(handle) => {
                    return Ok((
                        Self {
                            staging_path: path,
                            committed: false,
                        },
                        handle,
                    ));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn publish(parent: &Path, final_path: &Path, payload: &[u8]) -> io::Result<()> {
        let (mut guard, mut handle) = Self::create_unique(parent)?;
        handle.write_all(payload)?;
        drop(handle);
        fs::rename(&guard.staging_path, final_path)?;
        guard.committed = true;
        Ok(())
    }
}

impl Drop for AtomicStagingFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.staging_path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{self, atomic};
    use std::time::Duration;

    struct EphemeralCache {
        cache: Cache,
    }

    impl EphemeralCache {
        fn create() -> Self {
            let dir = next_staging_path(&std::env::temp_dir());
            fs::create_dir_all(&dir).expect("create temp cache dir");
            Self {
                cache: Cache { root: dir },
            }
        }
    }

    impl Drop for EphemeralCache {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.cache.root);
        }
    }

    struct ClosureConverter<F> {
        func: F,
    }

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for ClosureConverter<F> {
        fn id(&self) -> &'static str {
            "pegasus.cache.unit"
        }

        fn version(&self) -> u32 {
            1
        }

        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.func)(input)
        }
    }

    #[test]
    fn coalesces_concurrent_misses_to_single_execution() {
        const THREADS: usize = 12;
        let sandbox = EphemeralCache::create();
        let gate = sync::Barrier::new(THREADS);
        let executions = atomic::AtomicUsize::new(0);
        let conv = ClosureConverter {
            func: |bytes: &[u8]| {
                executions.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(40));
                Ok(bytes.iter().map(|b| b ^ 0x5A).collect())
            },
        };

        let expected: Vec<u8> = b"payload".iter().map(|b| b ^ 0x5A).collect();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let cache_ref = &sandbox.cache;
                let conv_ref = &conv;
                let gate_ref = &gate;
                let expected_ref = &expected;
                s.spawn(move || {
                    gate_ref.wait();
                    let artifact = cache_ref.get_or_convert(conv_ref, b"payload").unwrap();
                    assert_eq!(fs::read(artifact).unwrap(), *expected_ref);
                });
            }
        });

        let cached_path = sandbox.cache.get_or_convert(&conv, b"payload").unwrap();
        assert_eq!(fs::read(&cached_path).unwrap(), expected);
        assert_eq!(executions.load(Ordering::Relaxed), 1);
        assert!(!InFlightRegistry::contains(&cached_path));
    }

    #[test]
    fn distinct_keys_execute_concurrently() {
        let sandbox = EphemeralCache::create();
        let sync_pair = (Mutex::new(0usize), sync::Condvar::new());
        let conv = ClosureConverter {
            func: |bytes: &[u8]| {
                let (lock, cv) = &sync_pair;
                let mut active = lock.lock().unwrap();
                *active += 1;
                cv.notify_all();
                let (_guard, wait_res) = cv
                    .wait_timeout_while(active, Duration::from_secs(3), |n| *n < 2)
                    .unwrap();
                assert!(
                    !wait_res.timed_out(),
                    "distinct keys must not block each other"
                );
                Ok(bytes.to_vec())
            },
        };

        std::thread::scope(|s| {
            for sample in [b"alpha".as_slice(), b"beta".as_slice()] {
                let cache_ref = &sandbox.cache;
                let conv_ref = &conv;
                s.spawn(move || {
                    let out = cache_ref.get_or_convert(conv_ref, sample).unwrap();
                    assert_eq!(fs::read(out).unwrap(), sample);
                });
            }
        });
    }

    #[test]
    fn skips_preexisting_staging_collisions() {
        let sandbox = EphemeralCache::create();
        let conv = ClosureConverter {
            func: |bytes: &[u8]| Ok(bytes.to_vec()),
        };
        let target = sandbox
            .cache
            .path_for(&CacheKey::new(&conv, b"collision-test"));
        let bucket = target.parent().unwrap();
        fs::create_dir_all(bucket).unwrap();

        // Occupy the next 64 staging names this process would pick, so the
        // publish has to step past a long run of leftovers from a crashed run.
        let start_seq = STAGING_SEQ.load(Ordering::Relaxed);
        let pid = std::process::id();
        let leftover_count = 64u64;
        for offset in 0..leftover_count {
            let blocker = bucket.join(format!(".pegasus-stage-{pid}-{}", start_seq + offset));
            fs::write(&blocker, b"stale").unwrap();
        }

        let committed = sandbox
            .cache
            .get_or_convert(&conv, b"collision-test")
            .expect("staging collision must advance sequence and succeed");
        assert_eq!(fs::read(&committed).unwrap(), b"collision-test");
    }

    #[test]
    fn transient_error_leaves_slot_retryable() {
        let sandbox = EphemeralCache::create();
        let attempt = atomic::AtomicUsize::new(0);
        let conv = ClosureConverter {
            func: |bytes: &[u8]| {
                if attempt.fetch_add(1, Ordering::Relaxed) == 0 {
                    anyhow::bail!("simulated first-attempt failure");
                }
                Ok(bytes.to_vec())
            },
        };

        assert!(sandbox.cache.get_or_convert(&conv, b"retry-key").is_err());
        let ok_path = sandbox.cache.get_or_convert(&conv, b"retry-key").unwrap();
        assert_eq!(fs::read(&ok_path).unwrap(), b"retry-key");
        assert!(!InFlightRegistry::contains(&ok_path));
    }
}
