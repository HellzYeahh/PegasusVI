//! Warm pipeline manifest mapping title pipeline keys to on-disk blob names.
//!
//! During warm startup, unasked graphics pipelines that only need an on-disk cached blob
//! (`super::make`) can be skipped without translating their shaders or serializing their
//! host root signature when the manifest maps their 16-byte title key to a 16-byte blob key
//! whose file already exists on disk (`super::blobs::on_disk`).
//!
//! The manifest header stores a 32-byte BLAKE3 environment digest covering the deterministic
//! shader ABI fingerprint (translator sources, shader cache codec, explicit pipeline schema
//! version, static-sampler table ordering, diagnostics flag), translator settings, shader
//! replacements, Full RT configuration, GPU driver and Blackwell identity, loaded D3D12 DLL
//! metadata, and all non-runtime `PEGASUS_*`/`VKD3D_*` environment variables, plus the
//! 32-byte static shader ABI digest so external tools (like `pegasus-launcher`) can check
//! cache freshness without invalidating on non-shader executable rebuilds.

use std::{
    collections::HashMap,
    ffi::{OsStr, OsString},
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

const MANIFEST_FILENAME: &str = "warm-manifest-pegasus-v1.bin";
const MANIFEST_MAGIC: [u8; 8] = *b"PEGMAN02";
const FORMAT_SALT: &[u8] = b"pegasus-warm-manifest-v3";
const SHADER_ABI_SALT: &[u8] = b"pegasus-shader-abi-v2";
/// Explicit schema version bumped ONLY when pipeline descriptor/root-signature/blob layout changes.
const PIPELINE_DESC_SCHEMA_VERSION: u32 = 3;
const DIGEST_LEN: usize = 32;
/// Header layout (`PEGMAN02`): 8-byte magic + 32-byte full env digest + 32-byte static shader ABI.
const HEADER_LEN: usize = 8 + DIGEST_LEN + DIGEST_LEN;
const ENTRY_BYTES: usize = 32;

/// Our environment variables, named after their `PEGASUS_` prefix, that
/// change only scheduling, logging or the interface: never translated DXIL,
/// root signatures or cached pipeline blob names.
const RUNTIME_ONLY_KNOBS: &[&str] = &[
    "PRELOAD",
    "KEEP_GRAPHICS_PIPELINES",
    "KEEP_DRAWN_PIPELINES",
    "KEEP_WORLD_LOAD",
    "QUAD_PREWARM",
    "QUAD_VARIANT_WAIT",
    "PIPELINE_WAIT_MS",
    "PIPELINE_DROP_TIMEOUT_MS",
    "PREWARM_TIER",
    "PIPELINE_HOLD_PRIORITY",
    "PIPELINE_BLOBS_MEMORY_MB",
    "REFLEX_MIN_QUEUE",
    "REFLEX_OOB",
    "UNFOCUSED_FPS",
    "FG_MENU_PAUSE",
    "WORKER_STACK_MB",
    "LOG",
    "CARD_TIMES",
    "RT_STATS",
    "RT_BUILD",
    "WARM_MANIFEST",
    "AUTO_A",
    "EXIT_AFTER_S",
    "CAPTURE",
    "CAPTURE_NATIVE",
    "DIAG_SNAPSHOT_AT_S",
    "DIAG_SNAPSHOT_DIR",
    "ECOQOS",
    "PIX_MARKERS",
    "SUBRENDER_WORKERS",
    "CORES",
    "DSTORAGE_WORKERS",
    "DSTORAGE_CACHE_MB",
    "DSTORAGE_CACHE_GB",
    "DSTORAGE_CACHE",
    "DSTORAGE_STAGING_MB",
    "XMA_PRIORITY",
    "MUTE_AUDIO",
    "HITCH_MS",
    "DATA_DIR",
    "GAME_DIR",
    "CACHE_DIR",
    "DLSS_PATH",
    "DLSS_NR",
    "FSR_PATH",
    "XESS_PATH",
    "UPSCALER",
    "PERF_OVERLAY",
    "OVERLAY_STYLE",
    "DISPLAY_MODE",
    "HIDDEN_WINDOW",
    "START_MENU",
    "INPUT_SCRIPT",
    "CONTROLS",
    "PROMPTS",
    "LANG",
    "D3D_BG_OPT",
    "HITCH_LOG",
    "UAV_DEPTH",
    "CL12_ASYNC",
    "WIDE_DISPATCH_1D",
    "FAST_HEAP_TABLES",
    "HIGH_VRAM_RESIDENT",
    "DXCACHE_TRIM",
    "PATCH_CLZERO",
    "RAW_MOUSE_THREAD",
    "AUDIO_RT",
    "PSO_SEH_GUARD",
    "LOW_VRAM_SURVIVAL",
    "UMA_RECLAIM",
    "RESIDENT_UPLIFT",
    "TIGHT_ALIGNMENT",
    "RT_BLAS_VAULT",
    "RT_REFIT_STRIDE",
    "RT_HASH_INSTANCES",
    "FG_RT_WATER",
    "FG_RT_LIGHTS",
    "BAR_UPLOAD",
    "RAGE_HOOKS",
    "CHRONOS",
    "EARLY_KICK",
    "FAST_INDIRECT",
    "PRUNE_REDUNDANT_BARRIERS",
    "RDNA2_RT_SAFE",
    "INTEL_RT_SAFE",
    "CPU_PRIO_FIX",
    "JOB_POOL_TRIM",
    "SUBMIT_HOT_US",
    "LPT_DISPATCH",
    "PHASE78_OPT",
    "EARLY_REPLAY",
    "BIND_OPT",
    "SPACE2_COST",
    "FG_MEGA_BASELINE",
    "MESH_INDIRECT_BASELINE",
    "ZERO_REPLAY",
    "CLWB_LEDGER",
    "CLWB_VERIFY",
    "DIRECT_TEX_HANDLES",
    "MAX_FRAMES_IN_FLIGHT",
    "FG_PACE_MADE",
    "FG_SINGLE_SLOT",
    "DIRECT_RAGE",
    "RR2_GUIDES",
    "FG_LEAD_PACER",
    "TEXHEAP_COMPACT",
    "RESIDENCY_PRIORITY",
    "CRASH_SHIELDS",
    "CPU_TURBO",
    "XBL_STUB",
    "LPT_PRIORITY_BOOST",
    "BENCH_DRIVE",
];

/// Families of such variables, by what follows `PEGASUS_`.
const RUNTIME_ONLY_FAMILIES: [&str; 6] =
    ["PRELOAD_", "LOG_", "OPT_", "DLSS_NR_", "DLSSNR_", "SIM_"];

/// Whether `upper`, an upper-case variable name, is one of ours that only
/// changes how a run goes.
fn runtime_only(upper: &str) -> bool {
    upper.strip_prefix("PEGASUS_").is_some_and(|knob| {
        RUNTIME_ONLY_KNOBS.contains(&knob)
            || RUNTIME_ONLY_FAMILIES
                .iter()
                .any(|family| knob.starts_with(family))
    })
}

const ALLOWED_SWITCH_TOKENS: [&str; 9] = [
    "0", "off", "false", "no", "1", "on", "true", "yes", "verify",
];

/// Operating mode selected by `PEGASUS_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ManifestMode {
    Off,
    On,
    Verify,
}

/// Decision returned to `Pending::make` for a warmup pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmChoice {
    Build,
    Skip,
    Recheck,
}

/// Pipelines skipped undescribed via the warm manifest during this process run.
pub(crate) static WARM_SKIPS: AtomicU64 = AtomicU64::new(0);
/// Entries flagged as mismatched while running with `PEGASUS_WARM_MANIFEST=verify`.
pub(crate) static WARM_MISMATCHES: AtomicU64 = AtomicU64::new(0);
/// Cached count of entries in the active `PEGMAN02` warm pipeline manifest (lock-free).
static MANIFEST_ENTRIES: AtomicU64 = AtomicU64::new(0);

/// Returns the number of entries currently recorded in the `PEGMAN02` warm manifest.
#[inline]
pub(crate) fn entry_count() -> u64 {
    MANIFEST_ENTRIES.load(Ordering::Relaxed)
}

type KeyPair = ([u8; 16], [u8; 16]);
type ManifestMap = HashMap<[u8; 16], [u8; 16]>;

struct MutableCatalog {
    mapping: ManifestMap,
    modified: bool,
}

struct ActiveManifest {
    mode: ManifestMode,
    disk_path: PathBuf,
    env_digest: [u8; DIGEST_LEN],
    static_shader_abi: [u8; DIGEST_LEN],
    catalog: Mutex<MutableCatalog>,
}

static ACTIVE: OnceLock<ActiveManifest> = OnceLock::new();
static WRITE_SERIALIZER: Mutex<()> = Mutex::new(());

fn lock_catalog(active: &ActiveManifest) -> std::sync::MutexGuard<'_, MutableCatalog> {
    active.catalog.lock().unwrap_or_else(|p| p.into_inner())
}

fn parse_manifest_mode(raw: Option<&OsStr>) -> ManifestMode {
    let word = pegasus_core::switch::word_in("PEGASUS_WARM_MANIFEST", raw, &ALLOWED_SWITCH_TOKENS);
    let switched_off = matches!(word, Some("0" | "off" | "false" | "no"));
    if switched_off {
        ManifestMode::Off
    } else if word == Some("verify") {
        ManifestMode::Verify
    } else {
        ManifestMode::On
    }
}

/// Determines whether a warmup pipeline should skip description, verify against the manifest,
/// or follow the normal description path.
pub(crate) fn warm_decision(
    active_mode: ManifestMode,
    blob_only_warmup: bool,
    has_manifest_entry: bool,
    blob_present_on_disk: bool,
) -> WarmChoice {
    let ready = blob_only_warmup && has_manifest_entry && blob_present_on_disk;
    let instead = match active_mode {
        ManifestMode::Off => None,
        ManifestMode::On => Some(WarmChoice::Skip),
        ManifestMode::Verify => Some(WarmChoice::Recheck),
    };
    instead.filter(|_| ready).unwrap_or(WarmChoice::Build)
}

/// Loads and validates the warm manifest for the current build and runtime environment.
#[inline]
pub(crate) fn read_in() {
    if ACTIVE.get().is_some() {
        return;
    }
    let active_mode =
        parse_manifest_mode(pegasus_core::env::var_os("PEGASUS_WARM_MANIFEST").as_deref());
    if active_mode == ManifestMode::Off {
        tracing::info!("warm pipeline manifest disabled via PEGASUS_WARM_MANIFEST");
        return;
    }
    let Some(blobs_dir) = super::blobs::blob_folder() else {
        tracing::debug!("warm pipeline manifest inactive because disk blob cache is disabled");
        return;
    };

    let started = std::time::Instant::now();
    let static_shader_abi = static_shader_abi_digest();
    let Some(env_digest) = capture_environment_digest(blobs_dir, static_shader_abi) else {
        return;
    };
    let disk_path = blobs_dir.join(MANIFEST_FILENAME);

    let (mapping, load_status) = match std::fs::read(&disk_path) {
        Ok(raw_bytes) => match decode_manifest(&raw_bytes, &env_digest, &static_shader_abi) {
            Some(map) => (map, "matched"),
            None => (ManifestMap::new(), "stale_digest"),
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => (ManifestMap::new(), "absent"),
        Err(err) => {
            tracing::warn!(
                reason = %err,
                file_path = %disk_path.display(),
                "failed reading warm pipeline manifest; starting fresh"
            );
            (ManifestMap::new(), "io_error")
        }
    };

    let entry_count = mapping.len();
    let loaded = ActiveManifest {
        mode: active_mode,
        disk_path,
        env_digest,
        static_shader_abi,
        catalog: Mutex::new(MutableCatalog {
            mapping,
            modified: false,
        }),
    };
    if ACTIVE.set(loaded).is_err() {
        return;
    }
    MANIFEST_ENTRIES.store(entry_count as u64, Ordering::Relaxed);

    let elapsed_ms = started.elapsed().as_millis() as u64;
    if entry_count > 0 {
        tracing::info!(
            entries = entry_count,
            mode = ?active_mode,
            elapsed_ms,
            "warm pipeline manifest active"
        );
    } else {
        tracing::debug!(
            status = load_status,
            mode = ?active_mode,
            elapsed_ms,
            "warm pipeline manifest initialized empty"
        );
    }
}

/// Returns the active manifest mode (`ManifestMode::Off` before load or when disabled).
#[inline]
pub(crate) fn current_mode() -> ManifestMode {
    ACTIVE.get().map_or(ManifestMode::Off, |m| m.mode)
}

/// Looks up the expected 32-hex blob name for title pipeline key `title_key`.
pub(crate) fn expected(title_key: &str) -> Option<String> {
    let active = ACTIVE.get()?;
    let key_bytes = parse_hex16(title_key)?;
    let blob_bytes = *lock_catalog(active).mapping.get(&key_bytes)?;
    Some(format_hex16(&blob_bytes))
}

/// Records or invalidates the blob name mapping for `title_key`.
///
/// Entries using process-local static sampler slots (`ephemeral_sampler_key == true`) are
/// never persisted and remove any older mapping for `title_key`.
pub(crate) fn note(title_key: &str, blob_key: Option<String>, ephemeral_sampler_key: bool) {
    let Some(active) = ACTIVE.get() else {
        return;
    };
    let mut guard = lock_catalog(active);
    if apply_observation(
        &mut guard.mapping,
        title_key,
        blob_key.as_deref(),
        ephemeral_sampler_key,
    ) {
        guard.modified = true;
        MANIFEST_ENTRIES.store(guard.mapping.len() as u64, Ordering::Relaxed);
    }
}

fn apply_observation(
    table: &mut ManifestMap,
    title_key: &str,
    blob_key: Option<&str>,
    ephemeral: bool,
) -> bool {
    if ephemeral {
        return parse_hex16(title_key).is_some_and(|k| table.remove(&k).is_some());
    }
    blob_key.is_some_and(|b| upsert_hex_pair(table, title_key, b))
}

fn upsert_hex_pair(table: &mut ManifestMap, title_key: &str, blob_key: &str) -> bool {
    let (Some(k_bytes), Some(b_bytes)) = (parse_hex16(title_key), parse_hex16(blob_key)) else {
        return false;
    };
    table.insert(k_bytes, b_bytes) != Some(b_bytes)
}

/// Evicts any warm-manifest mapping for `title_key`.
pub(crate) fn forget(title_key: &str) {
    let (Some(active), Some(k_bytes)) = (ACTIVE.get(), parse_hex16(title_key)) else {
        return;
    };
    let mut guard = lock_catalog(active);
    if guard.mapping.remove(&k_bytes).is_some() {
        guard.modified = true;
    }
}

/// Checks a described blob name against the manifest expectation during `ManifestMode::Verify`.
pub(crate) fn verified(title_key: &str, expect_blob: &str, actual_blob: Option<&str>) -> bool {
    if actual_blob == Some(expect_blob) {
        return true;
    }
    let seen = WARM_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    if seen < 16 {
        tracing::warn!(
            title_key,
            expected = expect_blob,
            actual = actual_blob.unwrap_or("none"),
            "warm pipeline manifest verification mismatch; refreshing entry"
        );
    }
    false
}

/// Atomically flushes the warm manifest to disk if modified since the last write.
#[inline]
pub(crate) fn write_out() -> Option<io::Result<usize>> {
    let active = ACTIVE.get()?;
    let _write_lock = WRITE_SERIALIZER.lock().unwrap_or_else(|p| p.into_inner());
    let snapshot: Vec<KeyPair> = {
        let mut guard = lock_catalog(active);
        if !guard.modified {
            return None;
        }
        guard.modified = false;
        guard.mapping.iter().map(|(&k, &v)| (k, v)).collect()
    };

    let written = snapshot.len();
    let encoded = encode_manifest(&active.env_digest, &active.static_shader_abi, snapshot);
    match write_file_atomic(&active.disk_path, &encoded) {
        Ok(()) => {
            let skipped = WARM_SKIPS.load(Ordering::Relaxed);
            let mismatched = WARM_MISMATCHES.load(Ordering::Relaxed);
            tracing::debug!(
                entries = written,
                skipped,
                mismatched,
                "flushed warm pipeline manifest"
            );
            Some(Ok(written))
        }
        Err(err) => {
            lock_catalog(active).modified = true;
            Some(Err(err))
        }
    }
}

fn decode_manifest(
    raw: &[u8],
    expected_digest: &[u8; DIGEST_LEN],
    expected_static_abi: &[u8; DIGEST_LEN],
) -> Option<ManifestMap> {
    if raw.len() < HEADER_LEN
        || raw[..8] != MANIFEST_MAGIC
        || raw[8..8 + DIGEST_LEN] != expected_digest[..]
        || raw[8 + DIGEST_LEN..HEADER_LEN] != expected_static_abi[..]
    {
        return None;
    }
    let mut table = ManifestMap::new();
    for rec in raw[HEADER_LEN..].chunks_exact(ENTRY_BYTES) {
        let k: [u8; 16] = rec[..16].try_into().ok()?;
        let v: [u8; 16] = rec[16..32].try_into().ok()?;
        table.insert(k, v);
    }
    Some(table)
}

fn encode_manifest(
    env_digest: &[u8; DIGEST_LEN],
    static_abi: &[u8; DIGEST_LEN],
    mut pairs: Vec<KeyPair>,
) -> Vec<u8> {
    pairs.sort_unstable();
    let mut out = Vec::with_capacity(HEADER_LEN + pairs.len() * ENTRY_BYTES);
    out.extend_from_slice(&MANIFEST_MAGIC);
    out.extend_from_slice(env_digest);
    out.extend_from_slice(static_abi);
    for (k, v) in pairs {
        out.extend_from_slice(&k);
        out.extend_from_slice(&v);
    }
    out
}

fn write_file_atomic(target: &Path, payload: &[u8]) -> io::Result<()> {
    let staged = target.with_file_name(format!("warm-manifest-pegasus.{}.tmp", std::process::id()));
    let io_res = (|| -> io::Result<()> {
        let mut out = File::create(&staged)?;
        out.write_all(payload)?;
        out.sync_data()?;
        drop(out);
        std::fs::rename(&staged, target)?;
        Ok(())
    })();
    if io_res.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    io_res
}

fn parse_hex16(hex_text: &str) -> Option<[u8; 16]> {
    let raw = hex_text.as_bytes();
    if raw.len() != 32 {
        return None;
    }
    let hex_val = |byte: u8| -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        }
    };
    let mut decoded = [0u8; 16];
    for (dst, pair) in decoded.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = (hex_val(pair[0])? << 4) | hex_val(pair[1])?;
    }
    Some(decoded)
}

fn format_hex16(bytes: &[u8; 16]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut chars = String::with_capacity(32);
    for &b in bytes {
        chars.push(DIGITS[usize::from(b >> 4)] as char);
        chars.push(DIGITS[usize::from(b & 0x0f)] as char);
    }
    chars
}

/// Deterministic 256-bit digest of this binary's static shader/pipeline ABI
/// (translator sources, `shader_cache.rs` codec, crate version, explicit pipeline schema
/// version, static-sampler ordering identity, and diagnostics build bit).
///
/// Computed without GPU initialization so both `pegasus.exe shader-abi` and `pegasus-launcher`
/// can verify warm-manifest freshness in milliseconds across non-shader `.exe` rebuilds.
pub fn static_shader_abi_digest() -> [u8; DIGEST_LEN] {
    static DIGEST: OnceLock<[u8; DIGEST_LEN]> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let mut digest = blake3::Hasher::default();
        let mut push_slice = |data: &[u8]| {
            digest.update(&(data.len() as u64).to_le_bytes());
            digest.update(data);
        };
        push_slice(SHADER_ABI_SALT);
        for src in pegasus_shader::sources()
            .iter()
            .copied()
            .chain(std::iter::once(include_str!("../shader_cache.rs")))
        {
            push_slice(src.as_bytes());
        }
        push_slice(env!("CARGO_PKG_VERSION").as_bytes());
        push_slice(&PIPELINE_DESC_SCHEMA_VERSION.to_le_bytes());
        let sampler_table_digest = super::samplers::canonical_table_digest();
        push_slice(&sampler_table_digest);
        push_slice(&[u8::from(cfg!(feature = "diagnostics"))]);
        *digest.finalize().as_bytes()
    })
}

/// Lowercase 64-hex string form of [`static_shader_abi_digest`].
pub fn static_shader_abi_hex() -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let bytes = static_shader_abi_digest();
    let mut chars = String::with_capacity(DIGEST_LEN * 2);
    for b in bytes {
        chars.push(DIGITS[usize::from(b >> 4)] as char);
        chars.push(DIGITS[usize::from(b & 0x0f)] as char);
    }
    chars
}

/// Inputs that uniquely determine the mapping from a console pipeline key to its host blob key.
#[derive(Clone)]
struct EnvironmentInputs {
    blobs_dir: Vec<u8>,
    shader_abi_digest: [u8; 32],
    translator_digest: [u8; 32],
    diagnostics_build: bool,
    replacements_digest: [u8; 32],
    fullrt_flags: [u8; 6],
    rt_counts_active: bool,
    nv_driver: Option<u32>,
    nv_blackwell: bool,
    sampler_order_tag: &'static [u8],
    d3d12_dlls: [Vec<u8>; 2],
    sensitive_env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl EnvironmentInputs {
    fn compute_digest(&self) -> [u8; DIGEST_LEN] {
        let mut digest = blake3::Hasher::default();
        let mut push_slice = |data: &[u8]| {
            digest.update(&(data.len() as u64).to_le_bytes());
            digest.update(data);
        };

        push_slice(FORMAT_SALT);
        push_slice(&self.blobs_dir);
        push_slice(&self.shader_abi_digest);
        push_slice(&self.translator_digest);
        push_slice(&[u8::from(self.diagnostics_build)]);
        push_slice(&self.replacements_digest);
        push_slice(&self.fullrt_flags);
        push_slice(&[u8::from(self.rt_counts_active)]);

        let mut gpu_meta = [0u8; 6];
        gpu_meta[0] = u8::from(self.nv_driver.is_some());
        gpu_meta[1..5].copy_from_slice(&self.nv_driver.unwrap_or(0).to_le_bytes());
        gpu_meta[5] = u8::from(self.nv_blackwell);
        push_slice(&gpu_meta);

        push_slice(self.sampler_order_tag);
        for dll in &self.d3d12_dlls {
            push_slice(dll);
        }

        push_slice(&(self.sensitive_env.len() as u64).to_le_bytes());
        for (env_k, env_v) in &self.sensitive_env {
            push_slice(env_k);
            push_slice(env_v);
        }

        *digest.finalize().as_bytes()
    }
}

fn capture_environment_digest(
    blobs_dir: &Path,
    shader_abi_digest: [u8; 32],
) -> Option<[u8; DIGEST_LEN]> {
    let host_ref = crate::host::host();
    let inputs = EnvironmentInputs {
        blobs_dir: blobs_dir.as_os_str().as_encoded_bytes().to_vec(),
        shader_abi_digest,
        translator_digest: hash_translator_settings(),
        diagnostics_build: cfg!(feature = "diagnostics"),
        replacements_digest: crate::shader_replace::replacements_digest(),
        fullrt_flags: crate::fullrt::identity_bytes(),
        rt_counts_active: crate::shader_replace::rt_counts_on(),
        nv_driver: host_ref.and_then(|h| h.nv_driver()),
        nv_blackwell: host_ref.is_some_and(|h| h.on_blackwell()),
        sampler_order_tag: super::samplers::order_identity(),
        d3d12_dlls: [
            fingerprint_loaded_module("d3d12.dll"),
            fingerprint_loaded_module("D3D12Core.dll"),
        ],
        sensitive_env: collect_blob_affecting_env(std::env::vars_os()),
    };
    Some(inputs.compute_digest())
}

fn hash_translator_settings() -> [u8; 32] {
    crate::descriptor::host::probe_view_limit();
    let mut digest = blake3::Hasher::default();
    digest.update(&pegasus_shader::emit::loop_limit().to_le_bytes());
    digest.update(&pegasus_shader::emit::view_heap_limit().to_le_bytes());
    digest.update(&pegasus_shader::emit::view_title_limit().to_le_bytes());
    digest.update(&[
        u8::from(pegasus_shader::emit::host_uses_wave32()),
        pegasus_shader::emit::nv_mesh_ps_cbv_mode_tag(),
    ]);
    if pegasus_shader::emit::host_needs_wave32_pin() {
        digest.update(&pegasus_shader::emit::host_min_wave().to_le_bytes());
    }
    digest.update(&pegasus_shader::emit::host_float_bits().to_le_bytes());
    digest.update(&pegasus_shader::emit::shader_opt().to_le_bytes());

    digest.update(&(pegasus_shader::SWITCHES.len() as u64).to_le_bytes());
    for switch_name in pegasus_shader::SWITCHES {
        digest.update(&(switch_name.len() as u64).to_le_bytes());
        digest.update(switch_name.as_bytes());
        match std::env::var_os(switch_name) {
            Some(val) => {
                let raw = val.as_encoded_bytes();
                digest.update(&[1u8]);
                digest.update(&(raw.len() as u64).to_le_bytes());
                digest.update(raw);
            }
            None => {
                digest.update(&[0u8]);
            }
        }
    }
    *digest.finalize().as_bytes()
}

fn fingerprint_loaded_module(dll_name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt as _;
    use windows_sys::Win32::System::LibraryLoader as loader;

    const MAX_WIDE_LEN: usize = 32_768;
    let mut info = dll_name.as_bytes().to_vec();
    let wide_name: Vec<u16> = dll_name.encode_utf16().chain(std::iter::once(0)).collect();

    // SAFETY: NUL-terminated UTF-16 module name; returned handle is not refcounted.
    let module = unsafe { loader::GetModuleHandleW(wide_name.as_ptr()) };
    if module.is_null() {
        info.extend_from_slice(b"|unloaded");
        return info;
    }

    let mut path_buf = vec![0u16; MAX_WIDE_LEN];
    // SAFETY: valid HMODULE and writable UTF-16 buffer of MAX_WIDE_LEN elements.
    let written =
        unsafe { loader::GetModuleFileNameW(module, path_buf.as_mut_ptr(), MAX_WIDE_LEN as u32) }
            as usize;
    let Some(wide_path) = path_buf
        .get(..written)
        .filter(|s| !s.is_empty() && s.len() < MAX_WIDE_LEN)
    else {
        info.extend_from_slice(b"|path_truncated");
        return info;
    };

    let dll_path = PathBuf::from(OsString::from_wide(wide_path));
    info.extend_from_slice(b"|");
    info.extend_from_slice(dll_path.as_os_str().as_encoded_bytes());
    match std::fs::metadata(&dll_path) {
        Ok(found) => {
            info.extend_from_slice(&found.len().to_le_bytes());
            let mtime_ns = found
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            info.extend_from_slice(&mtime_ns.to_le_bytes());
        }
        Err(err) => {
            info.extend_from_slice(format!("|meta_err:{:?}", err.kind()).as_bytes());
        }
    }
    info
}

fn env_key_affects_pso_blobs(key: &OsStr) -> bool {
    let upper = key.to_string_lossy().to_ascii_uppercase();
    let in_namespace = upper.starts_with("PEGASUS_") || upper.starts_with("VKD3D_");
    if !in_namespace {
        return false;
    }
    pegasus_shader::SWITCHES.contains(&upper.as_str()) || !runtime_only(&upper)
}

fn collect_blob_affecting_env(
    iter: impl Iterator<Item = (OsString, OsString)>,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = iter
        .filter(|(k, _)| env_key_affects_pso_blobs(k))
        .map(|(k, v)| (k.as_encoded_bytes().to_vec(), v.as_encoded_bytes().to_vec()))
        .collect();
    pairs.sort();
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline_inputs() -> EnvironmentInputs {
        EnvironmentInputs {
            blobs_dir: b"C:/cache/pipelines/blobs".to_vec(),
            shader_abi_digest: [0x11; 32],
            translator_digest: [0x22; 32],
            diagnostics_build: false,
            replacements_digest: [0x33; 32],
            fullrt_flags: [0; 6],
            rt_counts_active: false,
            nv_driver: Some(61664),
            nv_blackwell: false,
            sampler_order_tag: b"title places",
            d3d12_dlls: [
                b"d3d12.dll|C:/System32/d3d12.dll".to_vec(),
                b"D3D12Core.dll|unloaded".to_vec(),
            ],
            sensitive_env: vec![(b"PEGASUS_TEST_VAR".to_vec(), b"1".to_vec())],
        }
    }

    #[test]
    fn every_environment_input_perturbs_digest() {
        type Mutator = fn(&mut EnvironmentInputs);
        let mutations: [(&str, Mutator); 18] = [
            ("blobs_dir", |i| i.blobs_dir.push(b'x')),
            ("shader_abi_digest", |i| i.shader_abi_digest[0] ^= 1),
            ("translator_digest", |i| i.translator_digest[31] ^= 1),
            ("diagnostics_build", |i| i.diagnostics_build = true),
            ("replacements_digest", |i| i.replacements_digest[7] ^= 1),
            ("fullrt_on", |i| i.fullrt_flags[0] = 1),
            ("fullrt_part", |i| i.fullrt_flags[4] = 1),
            ("rt_counts_active", |i| i.rt_counts_active = true),
            ("nv_driver_ver", |i| i.nv_driver = Some(61665)),
            ("nv_driver_none", |i| i.nv_driver = None),
            ("nv_blackwell", |i| i.nv_blackwell = true),
            ("sampler_ephemeral", |i| {
                i.sampler_order_tag = b"this run's places"
            }),
            ("sampler_unordered", |i| i.sampler_order_tag = b"unordered"),
            ("d3d12_dll", |i| i.d3d12_dlls[0].push(b'1')),
            ("d3d12core_dll", |i| {
                i.d3d12_dlls[1] = b"D3D12Core.dll|loaded".to_vec()
            }),
            ("env_val", |i| i.sensitive_env[0].1 = b"2".to_vec()),
            ("env_extra", |i| {
                i.sensitive_env
                    .push((b"VKD3D_CONFIG".to_vec(), b"fault".to_vec()))
            }),
            ("env_boundary", |i| {
                i.sensitive_env[0] = (b"PEGASUS_TEST_VAR1".to_vec(), Vec::new())
            }),
        ];

        let base_digest = baseline_inputs().compute_digest();
        assert_eq!(base_digest, baseline_inputs().compute_digest());
        let mut unique = std::collections::HashSet::from([base_digest]);
        for (label, mutate) in mutations {
            let mut copy = baseline_inputs();
            mutate(&mut copy);
            assert!(
                unique.insert(copy.compute_digest()),
                "{label} produced duplicate digest"
            );
        }
    }

    #[test]
    fn runtime_only_env_vars_excluded_while_shader_and_rt_vars_included() {
        for switch in pegasus_shader::SWITCHES.iter().copied().chain([
            "PEGASUS_SHADER_REPLACE",
            "PEGASUS_PIPELINE_BLOBS",
            "PEGASUS_FULL_RT",
            "PEGASUS_FULL_RT_PARTS",
            "PEGASUS_RT_COUNTS",
            "PEGASUS_HOST_FLOAT",
            "PEGASUS_D3D12_DEBUG",
        ]) {
            assert!(
                env_key_affects_pso_blobs(OsStr::new(switch)),
                "{switch} must invalidate manifest"
            );
            let knob = switch.strip_prefix("PEGASUS_").unwrap_or(switch);
            assert!(
                !RUNTIME_ONLY_KNOBS.contains(&knob),
                "{switch} is not a runtime knob"
            );
        }

        for knob in RUNTIME_ONLY_KNOBS
            .iter()
            .map(|name| format!("PEGASUS_{name}"))
        {
            assert!(
                !env_key_affects_pso_blobs(OsStr::new(&knob)),
                "{knob} must not invalidate manifest"
            );
        }

        let sample_vars = [
            "PEGASUS_PRELOAD",
            "PEGASUS_PRELOAD_FLUSH_S",
            "PEGASUS_LOG_FILE",
            "PEGASUS_OPT_TEST",
            "PEGASUS_CHRONOS",
            "PATH",
            "PEGASUS_PRELOADX",
            "PEGASUS_SHADER_REPLACE",
            "VKD3D_CONFIG",
        ];
        let kept = collect_blob_affecting_env(
            sample_vars
                .iter()
                .rev()
                .map(|k| (OsString::from(k), OsString::from("val"))),
        );
        let kept_names: Vec<&[u8]> = kept.iter().map(|(k, _)| k.as_slice()).collect();
        assert_eq!(
            kept_names,
            [
                &b"PEGASUS_PRELOADX"[..],
                b"PEGASUS_SHADER_REPLACE",
                b"VKD3D_CONFIG"
            ]
        );
    }

    #[test]
    fn binary_manifest_round_trips_ignores_torn_tail_and_writes_atomically() {
        let digest = [0x5a; DIGEST_LEN];
        let static_abi = [0xa5; DIGEST_LEN];
        let pairs = vec![
            ([1u8; 16], [2u8; 16]),
            ([3u8; 16], [4u8; 16]),
            ([5u8; 16], [6u8; 16]),
        ];
        let raw = encode_manifest(&digest, &static_abi, pairs.clone());
        assert_eq!(raw.len(), HEADER_LEN + 3 * ENTRY_BYTES);

        let expected: ManifestMap = pairs.iter().copied().collect();
        assert_eq!(
            decode_manifest(&raw, &digest, &static_abi),
            Some(expected.clone())
        );
        assert_eq!(
            raw,
            encode_manifest(&digest, &static_abi, pairs.iter().rev().copied().collect())
        );

        let mut torn = raw.clone();
        torn.extend_from_slice(&[0xff; ENTRY_BYTES - 1]);
        assert_eq!(
            decode_manifest(&torn, &digest, &static_abi),
            Some(expected.clone())
        );

        assert!(decode_manifest(&raw, &[0x99; DIGEST_LEN], &static_abi).is_none());
        assert!(decode_manifest(&raw, &digest, &[0x11; DIGEST_LEN]).is_none());
        let mut wrong_magic = raw.clone();
        wrong_magic[0] ^= 0xff;
        assert!(decode_manifest(&wrong_magic, &digest, &static_abi).is_none());
        assert!(decode_manifest(&raw[..HEADER_LEN - 1], &digest, &static_abi).is_none());
        assert_eq!(
            decode_manifest(&raw[..HEADER_LEN], &digest, &static_abi),
            Some(ManifestMap::new())
        );

        let mut overridden = raw.clone();
        overridden.extend_from_slice(&[3u8; 16]);
        overridden.extend_from_slice(&[9u8; 16]);
        assert_eq!(
            decode_manifest(&overridden, &digest, &static_abi)
                .unwrap()
                .get(&[3u8; 16]),
            Some(&[9u8; 16])
        );

        let hex = static_shader_abi_hex();
        assert_eq!(hex.len(), DIGEST_LEN * 2);
        assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert_eq!(hex, static_shader_abi_hex());

        let since_epoch = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        let nonce = since_epoch.as_nanos();
        let scratch = std::env::temp_dir().join(format!(
            "pegasus_warm_manifest_test_{}_{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let file_path = scratch.join(MANIFEST_FILENAME);
        write_file_atomic(&file_path, &raw).unwrap();
        write_file_atomic(&file_path, &overridden).unwrap();
        assert_eq!(std::fs::read(&file_path).unwrap(), overridden);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn hex16_validation_and_ephemeral_eviction_work_cleanly() {
        let k = "0123456789abcdef0123456789abcdef";
        let v1 = "fedcba9876543210fedcba9876543210";
        let v2 = "00112233445566778899aabbccddeeff";
        assert_eq!(parse_hex16(k).map(|b| format_hex16(&b)).as_deref(), Some(k));

        let mut map = ManifestMap::new();
        assert!(upsert_hex_pair(&mut map, k, v1));
        assert!(!upsert_hex_pair(&mut map, k, v1));

        let short_by_one = &k[..31];
        let long_by_one = format!("{k}0");
        let upper_half = format!("{}{}", k[..16].to_ascii_uppercase(), &k[16..]);
        let bad_digit = format!("{short_by_one}g");
        for invalid in [
            "",
            "short",
            short_by_one,
            &long_by_one,
            &upper_half,
            &bad_digit,
        ] {
            assert!(parse_hex16(invalid).is_none());
            assert!(!upsert_hex_pair(&mut map, invalid, v1));
            assert!(!upsert_hex_pair(&mut map, k, invalid));
        }

        // Ephemeral sampler observation drops the existing entry and never inserts a new one.
        assert!(apply_observation(&mut map, k, Some(v2), true));
        assert!(map.is_empty());
        assert!(!apply_observation(&mut map, k, Some(v2), true));
        assert!(apply_observation(&mut map, k, Some(v1), false));
        assert!(!apply_observation(&mut map, k, None, false));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn warm_decision_matrix_and_env_switch_parsing() {
        for m in [ManifestMode::Off, ManifestMode::On, ManifestMode::Verify] {
            // Every combination of warming, listed and on disk, as bits.
            for bits in 0..8u8 {
                let [warming, listed, disk] = [1, 2, 4].map(|bit| bits & bit != 0);
                // Off, on and verify, in the order `ManifestMode` lists them.
                let when_ready =
                    [WarmChoice::Build, WarmChoice::Skip, WarmChoice::Recheck][m as usize];
                let expect = if bits == 7 {
                    when_ready
                } else {
                    WarmChoice::Build
                };
                assert_eq!(warm_decision(m, warming, listed, disk), expect);
            }
        }

        for off_tok in ["0", "off", "OFF", " false ", "no", "No", "0\r"] {
            assert_eq!(
                parse_manifest_mode(Some(OsStr::new(off_tok))),
                ManifestMode::Off
            );
        }
        assert_eq!(
            parse_manifest_mode(Some(OsStr::new("verify"))),
            ManifestMode::Verify
        );
        assert_eq!(
            parse_manifest_mode(Some(OsStr::new(" Verify "))),
            ManifestMode::Verify
        );
        for on_tok in [
            None,
            Some("1"),
            Some(""),
            Some("on"),
            Some("TRUE"),
            Some("yes"),
            Some("invalid"),
        ] {
            assert_eq!(
                parse_manifest_mode(on_tok.map(OsStr::new)),
                ManifestMode::On
            );
        }
    }

    // The cases below were in the tests of the base commit and were left out
    // when those tests were merged; they are restored with their values.

    #[test]
    fn switch_words_outside_the_known_set_read_as_on() {
        assert_eq!(parse_manifest_mode(Some(OsStr::new(" "))), ManifestMode::On);
        for word in ["2", "disabled", "verify-all", "\"0\""] {
            assert_eq!(
                parse_manifest_mode(Some(OsStr::new(word))),
                ManifestMode::On,
                "{word:?}"
            );
        }
    }

    #[test]
    fn the_env_filter_drops_every_runtime_knob_and_ignores_case() {
        // Runtime knobs (dropped whatever their case), names outside the
        // namespace, and four that do shape blobs.
        let names: Vec<&str> = concat!(
            "PEGASUS_PRELOAD PEGASUS_PRELOAD_FLUSH_S PEGASUS_KEEP_GRAPHICS_PIPELINES ",
            "PEGASUS_KEEP_DRAWN_PIPELINES PEGASUS_KEEP_WORLD_LOAD PEGASUS_QUAD_PREWARM ",
            "PEGASUS_QUAD_VARIANT_WAIT PEGASUS_PIPELINE_BLOBS_MEMORY_MB PEGASUS_PIPELINE_WAIT_MS ",
            "PEGASUS_PIPELINE_HOLD_PRIORITY PEGASUS_WORKER_STACK_MB PEGASUS_LOG PEGASUS_LOG_FILE ",
            "PEGASUS_CARD_TIMES PEGASUS_WARM_MANIFEST pegasus_log PATH PEGASUSX PEGASUS_SHADER_REPLACE ",
            "VKD3D_CONFIG PEGASUS_PRELOADX Pegasus_Pipeline_Blobs"
        )
        .split(' ')
        .collect();
        let kept = collect_blob_affecting_env(
            names
                .iter()
                .rev()
                .map(|n| (OsString::from(n), OsString::from("v"))),
        );
        let kept: Vec<&[u8]> = kept.iter().map(|(n, _)| n.as_slice()).collect();
        assert_eq!(
            kept,
            [
                &b"PEGASUS_PRELOADX"[..],
                b"PEGASUS_SHADER_REPLACE",
                b"Pegasus_Pipeline_Blobs",
                b"VKD3D_CONFIG"
            ]
        );

        let runtime_only = "CAPTURE CAPTURE_NATIVE DIAG_SNAPSHOT_AT_S ECOQOS PIX_MARKERS SUBRENDER_WORKERS AUTO_A EXIT_AFTER_S PERF_OVERLAY OVERLAY_STYLE DISPLAY_MODE HIDDEN_WINDOW DATA_DIR";
        assert!(RUNTIME_ONLY_KNOBS.contains(&"HIDDEN_WINDOW"));
        for runtime in runtime_only
            .split(' ')
            .map(|tail| format!("PEGASUS_{tail}"))
        {
            assert!(
                !env_key_affects_pso_blobs(OsStr::new(&runtime)),
                "{runtime}"
            );
        }
    }

    #[test]
    fn hex_keys_reject_non_ascii_and_keep_one_entry() {
        let title_key = concat!("0123456789abcdef", "0123456789abcdef");
        let blob_name = concat!("fedcba9876543210", "fedcba9876543210");
        let mut map = ManifestMap::new();
        assert!(upsert_hex_pair(&mut map, title_key, blob_name));
        let accented = "0123456789abcdef0123456789abcd\u{e9}";
        assert!(parse_hex16(accented).is_none());
        assert!(!upsert_hex_pair(&mut map, accented, blob_name));
        assert!(!upsert_hex_pair(&mut map, title_key, accented));
        assert_eq!(map.len(), 1);
        assert_eq!(
            map.get(&parse_hex16(title_key).unwrap())
                .map(format_hex16)
                .as_deref(),
            Some(blob_name)
        );
    }

    #[test]
    fn a_run_own_sampler_name_never_enters_and_evicts_the_older_entry() {
        let title_key = concat!("0123456789abcdef", "0123456789abcdef");
        let blob_name = concat!("fedcba9876543210", "fedcba9876543210");
        let newer = concat!("0011223344556677", "8899aabbccddeeff");
        let mut map = ManifestMap::new();
        assert!(
            !apply_observation(&mut map, title_key, Some(blob_name), true),
            "nothing to drop"
        );
        assert!(map.is_empty());
        assert!(apply_observation(
            &mut map,
            title_key,
            Some(blob_name),
            false
        ));
        assert!(
            !apply_observation(&mut map, title_key, None, false),
            "no name leaves the entry"
        );
        assert_eq!(
            map.get(&parse_hex16(title_key).unwrap())
                .map(format_hex16)
                .as_deref(),
            Some(blob_name)
        );
        assert!(apply_observation(&mut map, title_key, Some(newer), true));
        assert!(map.is_empty());
        assert!(!apply_observation(&mut map, title_key, None, true));
        assert!(!apply_observation(
            &mut map,
            "not a key",
            Some(blob_name),
            true
        ));
    }

    #[test]
    fn anvilsim_and_rebar_knobs_are_strictly_runtime_only_and_never_invalidate_manifest() {
        for var in [
            "PEGASUS_SIM_VRAM_MB",
            "PEGASUS_SIM_RAM_MB",
            "PEGASUS_SIM_COMMIT_MB",
            "PEGASUS_SIM_NO_REBAR",
            "PEGASUS_BAR_UPLOAD",
            "PEGASUS_RAGE_HOOKS",
        ] {
            assert!(
                runtime_only(var),
                "{var} must be classified as runtime_only"
            );
            assert!(
                !env_key_affects_pso_blobs(OsStr::new(var)),
                "{var} must never invalidate PEGMAN02"
            );
        }
        let base_env = collect_blob_affecting_env(std::iter::empty());
        let with_sim = collect_blob_affecting_env(
            [
                ("PEGASUS_SIM_VRAM_MB", "8192"),
                ("PEGASUS_SIM_RAM_MB", "16384"),
                ("PEGASUS_SIM_COMMIT_MB", "24576"),
                ("PEGASUS_SIM_NO_REBAR", "1"),
                ("PEGASUS_BAR_UPLOAD", "0"),
                ("PEGASUS_RAGE_HOOKS", "0"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_eq!(base_env, with_sim);
    }

    #[test]
    fn pass22_runtime_knobs_never_invalidate_manifest() {
        for var in [
            "PEGASUS_EARLY_KICK",
            "PEGASUS_FAST_INDIRECT",
            "PEGASUS_PRUNE_REDUNDANT_BARRIERS",
            "PEGASUS_RDNA2_RT_SAFE",
            "PEGASUS_INTEL_RT_SAFE",
        ] {
            assert!(
                runtime_only(var),
                "{var} must be classified as runtime_only"
            );
            assert!(
                !env_key_affects_pso_blobs(OsStr::new(var)),
                "{var} must never invalidate PEGMAN02"
            );
        }
        let base_env = collect_blob_affecting_env(std::iter::empty());
        let with_rt_safe = collect_blob_affecting_env(
            [
                ("PEGASUS_RDNA2_RT_SAFE", "1"),
                ("PEGASUS_INTEL_RT_SAFE", "1"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_eq!(base_env, with_rt_safe);
    }

    #[test]
    fn pass23_runtime_knobs_never_invalidate_manifest() {
        for var in [
            "PEGASUS_CPU_PRIO_FIX",
            "PEGASUS_JOB_POOL_TRIM",
            "PEGASUS_SUBMIT_HOT_US",
            "PEGASUS_OPT_REFLEX_NO_STARVE",
            "PEGASUS_LPT_DISPATCH",
            "PEGASUS_PHASE78_OPT",
            "PEGASUS_EARLY_REPLAY",
            "PEGASUS_BIND_OPT",
        ] {
            assert!(
                runtime_only(var),
                "{var} must be classified as runtime_only"
            );
            assert!(
                !env_key_affects_pso_blobs(OsStr::new(var)),
                "{var} must never invalidate PEGMAN02"
            );
        }
        let base_env = collect_blob_affecting_env(std::iter::empty());
        let with_pass23 = collect_blob_affecting_env(
            [
                ("PEGASUS_CPU_PRIO_FIX", "0"),
                ("PEGASUS_JOB_POOL_TRIM", "1"),
                ("PEGASUS_SUBMIT_HOT_US", "200"),
                ("PEGASUS_OPT_REFLEX_NO_STARVE", "0"),
                ("PEGASUS_LPT_DISPATCH", "1"),
                ("PEGASUS_PHASE78_OPT", "1"),
                ("PEGASUS_EARLY_REPLAY", "1"),
                ("PEGASUS_BIND_OPT", "1"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_eq!(base_env, with_pass23);
    }

    #[test]
    fn d47_cost_controls_preserve_warm_manifest_exactly() {
        let keys = [
            "PEGASUS_SPACE2_COST",
            "PEGASUS_FG_MEGA_BASELINE",
            "PEGASUS_MESH_INDIRECT_BASELINE",
            "PEGASUS_ZERO_REPLAY",
        ];
        let digest = |value: Option<&str>| {
            let mut inputs = baseline_inputs();
            inputs.sensitive_env = collect_blob_affecting_env(
                std::iter::once(("PEGASUS_SPACE2".into(), "all".into())).chain(
                    value
                        .into_iter()
                        .flat_map(|v| keys.map(|k| (k.into(), v.into()))),
                ),
            );
            inputs.compute_digest()
        };
        for value in ["0", "1", "control", "control-compute"] {
            assert_eq!(digest(None), digest(Some(value)));
        }
        for key in keys {
            assert!(runtime_only(key));
            assert!(!env_key_affects_pso_blobs(OsStr::new(
                &key.to_ascii_lowercase()
            )));
            assert!(env_key_affects_pso_blobs(OsStr::new(&format!(
                "{key}_EXTRA"
            ))));
        }
        assert!(env_key_affects_pso_blobs(OsStr::new("PEGASUS_SPACE2")));
    }

    #[test]
    fn pass29c1_runtime_knobs_never_invalidate_manifest() {
        for var in [
            "PEGASUS_CLWB_LEDGER",
            "PEGASUS_CLWB_VERIFY",
            "PEGASUS_DIRECT_TEX_HANDLES",
        ] {
            assert!(
                runtime_only(var),
                "{var} must be classified as runtime_only"
            );
            assert!(
                !env_key_affects_pso_blobs(OsStr::new(var)),
                "{var} must never invalidate PEGMAN02"
            );
        }
        let base_env = collect_blob_affecting_env(std::iter::empty());
        let with_p29c1 = collect_blob_affecting_env(
            [
                ("PEGASUS_CLWB_LEDGER", "0"),
                ("PEGASUS_CLWB_VERIFY", "1"),
                ("PEGASUS_DIRECT_TEX_HANDLES", "0"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_eq!(base_env, with_p29c1);
    }

    #[test]
    fn compiler6_schema_bump_rejects_v370_manifest_and_keys_on_c6_switches() {
        // Reconstruct a v3.7.0 (`v1` ABI salt, `PIPELINE_DESC_SCHEMA_VERSION = 2`) static ABI digest.
        let mut old_abi = blake3::Hasher::default();
        let push = |h: &mut blake3::Hasher, data: &[u8]| {
            h.update(&(data.len() as u64).to_le_bytes());
            h.update(data);
        };
        push(&mut old_abi, b"pegasus-shader-abi-v1");
        for src in pegasus_shader::sources()
            .iter()
            .copied()
            .chain(std::iter::once(include_str!("../shader_cache.rs")))
        {
            push(&mut old_abi, src.as_bytes());
        }
        push(&mut old_abi, env!("CARGO_PKG_VERSION").as_bytes());
        push(&mut old_abi, &2u32.to_le_bytes());
        push(
            &mut old_abi,
            &super::super::samplers::canonical_table_digest(),
        );
        push(&mut old_abi, &[u8::from(cfg!(feature = "diagnostics"))]);
        let stale_abi = *old_abi.finalize().as_bytes();

        let cur_abi = static_shader_abi_digest();
        assert_ne!(
            stale_abi, cur_abi,
            "Compiler 6.0 schema bump (v2 salt + schema v3) must invalidate stale v3.7.0 ABI digests"
        );

        let cur_env = baseline_inputs().compute_digest();
        let stale_manifest = encode_manifest(&cur_env, &stale_abi, vec![([1u8; 16], [2u8; 16])]);
        assert!(
            decode_manifest(&stale_manifest, &cur_env, &cur_abi).is_none(),
            "stale v3.7.0 PEGMAN02 manifest bytes must fail decode_manifest cleanly"
        );

        // `PEGASUS_C6_OPT` and `PEGASUS_C6_TABLES` alter emitted DXIL/root sigs and MUST perturb manifest digest.
        for var in ["PEGASUS_C6_OPT", "PEGASUS_C6_TABLES"] {
            assert!(
                pegasus_shader::SWITCHES.contains(&var),
                "{var} must be registered in pegasus_shader::SWITCHES"
            );
            assert!(
                env_key_affects_pso_blobs(OsStr::new(var)),
                "{var} must perturb warm pipeline manifest digest"
            );
        }
        assert_eq!(pegasus_shader::SHADER_CACHE_SCHEMA_VERSION, 6);
    }
}
