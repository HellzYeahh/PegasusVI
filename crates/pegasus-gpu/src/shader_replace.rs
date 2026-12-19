//! Hand-authored DXIL shader replacement loader and dual-heap variant selector.
//!
//! Replacement shaders live in a directory resolved once at startup via [`load_overrides`]
//! (`PEGASUS_SHADER_REPLACE`, `<exe_dir>/shader-replace`, or `<exe_dir>/../../shader-replace`).
//! Files are keyed by `<16-lowercase-hex>.<vertex|pixel|compute|mesh>.dxil` with optional
//! sidecars:
//! - `.views`: ray-tracing acceleration structure (`RTAS`) root views, optional `positions`
//!   triangle-pool bindings, and optional `heap` view-heap RTAS usage.
//! - `.interface`: minimal binding interface for programs whose console binary cannot be
//!   automatically translated.
//! - Variant subdirectories: `heap-2097152/` (AMD / uncapped 2M descriptor heap builds),
//!   `nvidia-od/` (Blackwell `ptxas` OOM workaround), `full-rt/`, and `counts/` (diagnostics
//!   ray counters), plus their `heap-2097152/` pairings.
//!
//! Dual-heap safety invariant: when the host probes a `2,097,152`-view heap (AMD Windows &
//! Linux/Proton RADV), [`select_heap_binary`] requires the matching `heap-2097152/` variant
//! and fails closed (`Err`) if absent so a `1,000,000`-view replacement is never bound on a
//! `2M` heap.

use std::collections::{BTreeSet, HashMap};
use std::ffi;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use pegasus_shader::emit::sites as rt_sites;
use pegasus_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
    StaticSampler, USER_DATA_SPACE, USER_GROUP_BASE, UserData,
};
use pegasus_shader::{
    Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind,
};

const STAGE_SPECS: [(ShaderKind, &str); 4] = [
    (ShaderKind::Vertex, "vertex"),
    (ShaderKind::Pixel, "pixel"),
    (ShaderKind::Compute, "compute"),
    (ShaderKind::Mesh, "mesh"),
];

/// Every directory scanned when computing replacement folder identity and loading variants.
const ALL_VARIANT_SUBDIRS: [&str; 12] = [
    "",
    "heap-2097152",
    "nvidia-od",
    "nvidia-od/heap-2097152",
    "full-rt",
    "full-rt/heap-2097152",
    "counts",
    "counts/heap-2097152",
    "var-lds",
    "var-lds/heap-2097152",
    "no-local-exposure",
    "no-local-exposure/heap-2097152",
];

/// Probed null-slot index (`views - 1`) for portable `1,000,000`-view heaps (NVIDIA default).
const LIMIT_PORTABLE_1M: u32 = crate::descriptor::host::PORTABLE_VIEWS - 1;
/// Probed null-slot index (`views - 1`) for uncapped `2,097,152`-view heaps (AMD/RADV).
const LIMIT_UNCAPPED_2M: u32 = crate::descriptor::host::UNCAPPED_VIEWS - 1;

const PSV_RES_KIND_RTAS: u32 = 16;
const SHADOW_TILED_CASCADES_HASH: &str = "191ecaed66eea3b1";

/// Maps a hardware shader stage to its replacement filename stage token.
pub fn stage_name(hw_stage: HwStage) -> Option<&'static str> {
    match hw_stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// Compact 64-bit representation of a 16-digit lowercase hexadecimal shader hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ProgramDigest(u64);

impl ProgramDigest {
    fn from_hex(text: &str) -> Option<Self> {
        let raw = text.as_bytes();
        if raw.len() != 16 || !raw.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(text, 16).ok().map(Self)
    }
}

#[derive(Debug, Clone, Copy)]
struct PsvResourceBinding {
    res_type: u32,
    reg_space: u32,
    reg_lo: u32,
    reg_hi: u32,
    is_rtas: bool,
}

impl fmt::Display for PsvResourceBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (prefix, desc) = match (self.res_type, self.is_rtas) {
            (1, _) => ('s', "sampler"),
            (2, _) => ('b', "CBV"),
            (3, _) => ('t', "typed-srv"),
            (4, true) => ('t', "rtas"),
            (4, false) => ('t', "raw-srv"),
            (5, _) => ('t', "structured-srv"),
            (6, _) => ('u', "typed-uav"),
            (7, _) => ('u', "raw-uav"),
            (8, _) => ('u', "structured-uav"),
            (9, _) => ('u', "counter-uav"),
            _ => ('?', "unknown-resource"),
        };
        write!(f, "{desc} {prefix}{}", self.reg_lo)?;
        if self.reg_hi != self.reg_lo {
            write!(f, "..{}", self.reg_hi)?;
        }
        write!(f, " space{}", self.reg_space)
    }
}

/// RTAS view declaration loaded from `<hash>.<stage>.views`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RtasViewDecl {
    view_index: u8,
    root_param: u8,
    table_dword: u32,
    needs_positions: bool,
}

/// Standalone binding declaration loaded from `<hash>.<stage>.interface` for untranslatable shaders.
#[derive(Debug, Clone, Default)]
struct StandaloneInterface {
    group_base_ud: Option<u32>,
    bind_strides: bool,
    immediate_samplers: Vec<([u32; 4], bool)>,
}

/// Validated single DXIL replacement binary and its extracted PSV0 binding table.
struct ReplacementBinary {
    disk_path: PathBuf,
    dxil_bytes: Vec<u8>,
    recomputed_hash: bool,
    psv_bindings: Vec<PsvResourceBinding>,
}

/// Pair of portable (`1M` heap) and optional uncapped (`2M` heap) binaries for one build mode.
struct HeapVariantPair {
    portable_1m: ReplacementBinary,
    uncapped_2m: Option<ReplacementBinary>,
}

/// Complete replacement entry for one `(ProgramDigest, stage)` key.
struct ReplacementBundle {
    default_pair: HeapVariantPair,
    nvidia_od_pair: Option<HeapVariantPair>,
    full_rt_pair: Option<HeapVariantPair>,
    counting_pair: Option<HeapVariantPair>,
    var_lds_pair: Option<HeapVariantPair>,
    rtas_views: Vec<RtasViewDecl>,
    uses_heap_rtas: bool,
    standalone_iface: Option<StandaloneInterface>,
}

type BundleCatalog = HashMap<(ProgramDigest, &'static str), ReplacementBundle>;

static CATALOG: OnceLock<Result<BundleCatalog, String>> = OnceLock::new();
static SNAPSHOT_FINGERPRINT: OnceLock<[u8; 32]> = OnceLock::new();

static STAT_REPLACED: AtomicU64 = AtomicU64::new(0);
static STAT_REFUSED: AtomicU64 = AtomicU64::new(0);
static STAT_UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
static STAT_STANDALONE: AtomicU64 = AtomicU64::new(0);

static ACTIVE_HEAP_RTAS_PROGRAMS: Mutex<Vec<ProgramDigest>> = Mutex::new(Vec::new());

/// Returns whether RT ray-counting replacement builds (`counts/`) are enabled via `PEGASUS_RT_COUNTS`.
#[inline]
pub(crate) fn rt_counts_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = pegasus_core::env::var("PEGASUS_RT_COUNTS")
            .is_ok_and(|raw| !matches!(raw.trim(), "" | "0"));
        if enabled {
            tracing::info!(
                "PEGASUS_RT_COUNTS active: loading RT counting shader variants (elevated GPU bus overhead)"
            );
        }
        enabled
    })
}

/// Computes a 32-byte digest of the replacement configuration and loaded folder contents
/// for warm pipeline manifest validation (`pipeline::manifest`).
#[inline]
pub(crate) fn replacements_digest() -> [u8; 32] {
    let mut digest = blake3::Hasher::default();
    digest.update(&[
        u8::from(replacements_disabled()),
        u8::from(crate::agility12::var_lds_cs_on()),
    ]);
    match CATALOG.get() {
        None => {
            digest.update(b"state:uninitialized");
        }
        Some(Err(reason)) => {
            digest.update(b"state:error:");
            digest.update(reason.as_bytes());
        }
        Some(Ok(_loaded)) => {
            digest.update(b"state:loaded:");
            let snap = SNAPSHOT_FINGERPRINT
                .get()
                .map_or(&[0u8; 32][..], |bytes| bytes.as_slice());
            digest.update(snap);
        }
    }
    *digest.finalize().as_bytes()
}

fn compute_directory_fingerprint(root: &Path, disable_local_exposure: bool) -> [u8; 32] {
    let mut digest = blake3::Hasher::default();
    let mut feed_chunk = |data: &[u8]| {
        digest.update(&(data.len() as u64).to_le_bytes());
        digest.update(data);
    };

    feed_chunk(root.as_os_str().as_encoded_bytes());
    if disable_local_exposure {
        feed_chunk(b"no-local-exposure");
    }
    for subdir in ALL_VARIANT_SUBDIRS {
        let target_dir = if subdir.is_empty() {
            root.to_path_buf()
        } else {
            root.join(subdir)
        };
        let Ok(iter) = std::fs::read_dir(&target_dir) else {
            feed_chunk(format!("{subdir}|absent").as_bytes());
            continue;
        };
        let mut filenames: Vec<_> = iter
            .flatten()
            .filter(|entry| entry.path().is_file())
            .map(|entry| entry.file_name())
            .collect();
        filenames.sort();
        feed_chunk(format!("{subdir}|count={}", filenames.len()).as_bytes());
        for fname in filenames {
            feed_chunk(fname.as_encoded_bytes());
            match std::fs::read(target_dir.join(&fname)) {
                Ok(content) => feed_chunk(&content),
                Err(err) => feed_chunk(format!("io_err:{:?}", err.kind()).as_bytes()),
            }
        }
    }
    *digest.finalize().as_bytes()
}

fn replacements_disabled() -> bool {
    pegasus_core::env::var("PEGASUS_SHADER_REPLACE").is_ok_and(|val| is_disable_token(&val))
}

fn is_disable_token(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
}

fn parse_env_dir(raw: &ffi::OsStr) -> Option<PathBuf> {
    match raw.to_str() {
        Some(text) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
        }
        None => Some(PathBuf::from(raw)),
    }
}

fn resolve_replace_dir() -> Result<PathBuf, String> {
    if let Some(custom) =
        pegasus_core::env::var_os("PEGASUS_SHADER_REPLACE").and_then(|v| parse_env_dir(&v))
    {
        return Ok(custom);
    }
    let exe_path = std::env::current_exe().map_err(|err| {
        format!("unable to locate executable directory for shader-replace: {err}")
    })?;
    let exe_dir = exe_path.parent().unwrap_or_else(|| Path::new("."));
    let mut candidates = vec![exe_dir.join("shader-replace")];
    if let Some(build_root) = exe_dir.parent().and_then(Path::parent) {
        candidates.push(build_root.join("shader-replace"));
    }
    if let Some(found) = candidates.iter().find(|dir| dir.is_dir()) {
        return Ok(found.clone());
    }
    let searched: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
    Err(format!(
        "shader-replace directory not found in [{}] (override with PEGASUS_SHADER_REPLACE=<dir>)",
        searched.join(", ")
    ))
}

/// Scans and validates the replacement shader directory once per process.
#[inline]
pub fn load_overrides() -> Result<(), String> {
    load_title_overrides(false)
}

/// Apply the title's restart-only choice during the first and only scan.
/// The pipeline manifest must describe the same choice as the catalog.
pub fn load_title_overrides(disable_local_exposure: bool) -> Result<(), String> {
    let init = CATALOG.get_or_init(|| {
        if replacements_disabled() {
            tracing::info!(
                "shader replacements disabled via PEGASUS_SHADER_REPLACE; using translated shaders exclusively"
            );
            return Ok(BundleCatalog::new());
        }
        let dir = resolve_replace_dir()?;
        let _ = SNAPSHOT_FINGERPRINT.set(compute_directory_fingerprint(&dir, disable_local_exposure));
        scan_replace_directory(&dir, disable_local_exposure)
    });
    match init {
        Ok(_) => Ok(()),
        Err(err) => Err(err.clone()),
    }
}

fn catalog_ref() -> &'static BundleCatalog {
    CATALOG
        .get()
        .and_then(|res| res.as_ref().ok())
        .expect("shader_replace::open must succeed before querying replacements")
}

fn lookup_bundle(hash_hex: &str, stage_tag: &str) -> Option<&'static ReplacementBundle> {
    let canonical_stage = STAGE_SPECS.iter().find(|(_, name)| *name == stage_tag)?.1;
    let digest = ProgramDigest::from_hex(hash_hex)?;
    catalog_ref().get(&(digest, canonical_stage))
}

fn parse_filename_key(
    filename: &str,
    ext: &str,
) -> Option<(ProgramDigest, &'static str, ShaderKind)> {
    let stem = filename.strip_suffix(ext)?;
    let (hash_part, stage_part) = stem.split_once('.')?;
    let digest = ProgramDigest::from_hex(hash_part)?;
    let &(shader_kind, canonical_stage) = STAGE_SPECS.iter().find(|(_, s)| *s == stage_part)?;
    Some((digest, canonical_stage, shader_kind))
}

fn scan_replace_directory(
    root: &Path,
    disable_local_exposure: bool,
) -> Result<BundleCatalog, String> {
    let read_iter = std::fs::read_dir(root).map_err(|err| {
        format!(
            "failed reading shader-replace directory {}: {err}",
            root.display()
        )
    })?;

    let mut all_paths: Vec<PathBuf> = read_iter
        .flatten()
        .map(|entry| entry.path())
        .filter(|candidate| candidate.is_file())
        .collect();
    all_paths.sort();

    let mut dxil_paths = Vec::new();
    let mut views_paths = Vec::new();
    let mut iface_paths = Vec::new();
    for entry_path in all_paths {
        match entry_path.extension().and_then(ffi::OsStr::to_str) {
            Some("views") => views_paths.push(entry_path),
            Some("interface") => iface_paths.push(entry_path),
            _ => dxil_paths.push(entry_path),
        }
    }

    let mut bundles: BundleCatalog = HashMap::new();
    let mut refused_total = 0u64;

    for dxil_path in dxil_paths {
        match load_dxil_binary(&dxil_path) {
            Ok((digest, stage, binary)) => {
                let fname = binary
                    .disk_path
                    .file_name()
                    .expect("loaded file has filename")
                    .to_owned();
                let default_pair = build_heap_pair(root, "", &fname, binary, &mut refused_total);
                let default_pair = if disable_local_exposure
                    && fname == "7c649c422f6208e4.pixel.dxil"
                {
                    load_optional_pair(root, "no-local-exposure", &fname, &mut refused_total)
                        .unwrap_or_else(|| {
                            tracing::warn!("local exposure override unavailable, keeping stock");
                            default_pair
                        })
                } else {
                    default_pair
                };
                let nvidia_od_pair =
                    load_optional_pair(root, "nvidia-od", &fname, &mut refused_total);
                let full_rt_pair = load_optional_pair(root, "full-rt", &fname, &mut refused_total);
                let counting_pair = load_optional_pair(root, "counts", &fname, &mut refused_total);
                let var_lds_pair = load_optional_pair(root, "var-lds", &fname, &mut refused_total);

                bundles.insert(
                    (digest, stage),
                    ReplacementBundle {
                        default_pair,
                        nvidia_od_pair,
                        full_rt_pair,
                        counting_pair,
                        var_lds_pair,
                        rtas_views: Vec::new(),
                        uses_heap_rtas: false,
                        standalone_iface: None,
                    },
                );
            }
            Err(reason) => {
                refused_total += 1;
                tracing::warn!(
                    file_path = %dxil_path.display(),
                    reason = %reason,
                    "refused shader replacement file; falling back to translation"
                );
            }
        }
    }

    for views_path in views_paths {
        let fname = file_name_text(&views_path);
        let outcome = parse_filename_key(fname, ".views")
            .ok_or_else(|| {
                String::from(
                    "filename must match <16-lowercase-hex>.<vertex|pixel|compute|mesh>.views",
                )
            })
            .and_then(|(digest, stage, _)| {
                let map_key = (digest, stage);
                if !bundles.contains_key(&map_key) {
                    return Err(format!(
                        ".views sidecar lacks matching {:016x}.{stage}.dxil",
                        digest.0
                    ));
                }
                match parse_views_sidecar(&views_path) {
                    Ok((decls, uses_heap)) => {
                        let bundle = bundles.get_mut(&map_key).expect("key verified present");
                        bundle.rtas_views = decls;
                        bundle.uses_heap_rtas = uses_heap;
                        Ok(())
                    }
                    Err(err) => {
                        let removed_path = bundles
                            .remove(&map_key)
                            .map(|b| b.default_pair.portable_1m.disk_path.display().to_string())
                            .unwrap_or_default();
                        Err(format!(
                            "{err}; withdrawing companion replacement {removed_path}"
                        ))
                    }
                }
            });
        if let Err(reason) = outcome {
            refused_total += 1;
            tracing::warn!(
                file_path = %views_path.display(),
                reason = %reason,
                "refused .views declaration; falling back to translation"
            );
        }
    }

    for iface_path in iface_paths {
        let fname = file_name_text(&iface_path);
        let outcome = parse_filename_key(fname, ".interface")
            .ok_or_else(|| {
                String::from(
                    "filename must match <16-lowercase-hex>.<vertex|pixel|compute|mesh>.interface",
                )
            })
            .and_then(|(digest, stage, _)| {
                let map_key = (digest, stage);
                if !bundles.contains_key(&map_key) {
                    return Err(format!(
                        ".interface sidecar lacks matching {:016x}.{stage}.dxil",
                        digest.0
                    ));
                }
                let iface = parse_interface_sidecar(&iface_path)?;
                bundles
                    .get_mut(&map_key)
                    .expect("key verified present")
                    .standalone_iface = Some(iface);
                Ok(())
            });
        if let Err(reason) = outcome {
            refused_total += 1;
            tracing::warn!(
                file_path = %iface_path.display(),
                reason = %reason,
                "refused .interface declaration"
            );
        }
    }

    let heap_2m_pairs = bundles
        .values()
        .filter(|b| b.default_pair.uncapped_2m.is_some())
        .count();
    let rtas_view_bundles = bundles
        .values()
        .filter(|b| !b.rtas_views.is_empty())
        .count();
    let standalone_interfaces = bundles
        .values()
        .filter(|b| b.standalone_iface.is_some())
        .count();

    STAT_REFUSED.fetch_add(refused_total, Ordering::Relaxed);
    tracing::info!(
        dir = %root.display(),
        bundles = bundles.len(),
        heap_2m_pairs,
        rtas_view_bundles,
        standalone_interfaces,
        refused = refused_total,
        "loaded shader replacement catalog"
    );
    Ok(bundles)
}

fn load_variant_binary(
    candidate: &Path,
    tag: &str,
    refused_cnt: &mut u64,
) -> Option<ReplacementBinary> {
    if !candidate.is_file() {
        return None;
    }
    match load_dxil_binary(candidate) {
        Ok((_, _, bin)) => Some(bin),
        Err(reason) => {
            *refused_cnt += 1;
            tracing::warn!(
                file_path = %candidate.display(),
                variant = tag,
                reason = %reason,
                "refused shader replacement variant"
            );
            None
        }
    }
}

fn build_heap_pair(
    root: &Path,
    mode_subdir: &str,
    filename: &ffi::OsStr,
    portable_1m: ReplacementBinary,
    refused_cnt: &mut u64,
) -> HeapVariantPair {
    let heap_2m_path = if mode_subdir.is_empty() {
        root.join("heap-2097152").join(filename)
    } else {
        root.join(mode_subdir).join("heap-2097152").join(filename)
    };
    let label = if mode_subdir.is_empty() {
        "heap-2097152"
    } else {
        mode_subdir
    };
    let uncapped_2m = load_variant_binary(&heap_2m_path, label, refused_cnt);
    HeapVariantPair {
        portable_1m,
        uncapped_2m,
    }
}

fn load_optional_pair(
    root: &Path,
    mode_subdir: &str,
    filename: &ffi::OsStr,
    refused_cnt: &mut u64,
) -> Option<HeapVariantPair> {
    let base_path = root.join(mode_subdir).join(filename);
    let portable_1m = load_variant_binary(&base_path, mode_subdir, refused_cnt)?;
    Some(build_heap_pair(
        root,
        mode_subdir,
        filename,
        portable_1m,
        refused_cnt,
    ))
}

/// A path's last component as text; empty when it has none or it is not UTF-8.
fn file_name_text(path: &Path) -> &str {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("")
}

fn load_dxil_binary(
    disk_path: &Path,
) -> Result<(ProgramDigest, &'static str, ReplacementBinary), String> {
    let fname = file_name_text(disk_path);
    let Some((digest, stage, expected_kind)) = parse_filename_key(fname, ".dxil") else {
        let msg = "expected filename <16-lowercase-hex>.<vertex|pixel|compute|mesh>.dxil";
        return Err(msg.to_owned());
    };

    let mut dxil_bytes = std::fs::read(disk_path).map_err(|err| format!("read failed: {err}"))?;
    let parsed =
        Container::parse(&dxil_bytes).map_err(|err| format!("invalid DXBC container: {err}"))?;
    if parsed.size != dxil_bytes.len() {
        return Err(format!(
            "file length {} mismatches container header size {}",
            dxil_bytes.len(),
            parsed.size
        ));
    }

    let dxil_part = parsed
        .part(FourCC::DXIL)
        .ok_or_else(|| "missing DXIL section in container".to_owned())?;
    let program = DxilProgram::parse(dxil_part.data)
        .map_err(|err| format!("DXIL bitcode header invalid: {err}"))?;
    if program.kind != expected_kind {
        return Err(format!(
            "container stage {:?} mismatches filename stage '{stage}'",
            program.kind
        ));
    }
    if parsed.part(FourCC::RTS0).is_some() {
        let msg = "replacement must not embed an RTS0 root signature; root signature is derived from translation";
        return Err(msg.to_owned());
    }

    let psv_bindings = extract_psv0_bindings(&parsed)?;
    let expected_hash = pegasus_shader::emit::container_digest(&dxil_bytes);
    let recomputed_hash = dxil_bytes[4..20] != expected_hash;
    if recomputed_hash {
        dxil_bytes[4..20].copy_from_slice(&expected_hash);
    }

    let binary = ReplacementBinary {
        disk_path: disk_path.to_path_buf(),
        dxil_bytes,
        recomputed_hash,
        psv_bindings,
    };
    Ok((digest, stage, binary))
}

fn extract_psv0_bindings(container: &Container) -> Result<Vec<PsvResourceBinding>, String> {
    let Some(psv_section) = container.part(FourCC::PSV0) else {
        return Err("container lacks PSV0 reflection section".to_owned());
    };
    let psv_data = psv_section.data;

    let read_u32 = |offset: usize| -> Result<u32, String> {
        let slice = psv_data
            .get(offset..offset + 4)
            .ok_or_else(|| "PSV0 reflection section truncated".to_owned())?;
        Ok(u32::from_le_bytes(slice.try_into().expect("4-byte slice")))
    };

    let info_bytes = read_u32(0)? as usize;
    let binding_count = read_u32(4 + info_bytes)? as usize;
    if binding_count == 0 {
        return Ok(Vec::new());
    }
    let record_stride = read_u32(8 + info_bytes)? as usize;
    if record_stride < 16 {
        return Err(format!(
            "invalid PSV0 resource record stride: {record_stride}"
        ));
    }

    let mut out = Vec::with_capacity(binding_count);
    for idx in 0..binding_count {
        let base = 12 + info_bytes + idx * record_stride;
        let res_type = read_u32(base)?;
        let reg_space = read_u32(base + 4)?;
        let reg_lo = read_u32(base + 8)?;
        let reg_hi = read_u32(base + 12)?;
        let is_rtas = record_stride >= 24 && read_u32(base + 16)? == PSV_RES_KIND_RTAS;
        out.push(PsvResourceBinding {
            res_type,
            reg_space,
            reg_lo,
            reg_hi,
            is_rtas,
        });
    }
    Ok(out)
}

fn parse_views_sidecar(path: &Path) -> Result<(Vec<RtasViewDecl>, bool), String> {
    let content = std::fs::read_to_string(path).map_err(|err| format!("read failed: {err}"))?;
    let mut decls = Vec::new();
    let mut heap_flag = false;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let trimmed = raw_line.split('#').next().unwrap_or_default().trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "heap" {
            heap_flag = true;
            continue;
        }
        let line_no = line_idx + 1;
        let mut tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let needs_positions = tokens.len() == 4 && tokens[3] == "positions";
        if needs_positions {
            tokens.pop();
        }
        if tokens.len() != 3 {
            return Err(format!(
                "line {line_no}: expected `<view_index> <root_param> <dword> [positions]`"
            ));
        }
        let parse_dec = |tok: &str| {
            u32::from_str_radix(tok, 10)
                .map_err(|_| format!("line {line_no}: expected unsigned decimal integers"))
        };
        let view_k = parse_dec(tokens[0])?;
        let param_slot = parse_dec(tokens[1])?;
        let table_dword = parse_dec(tokens[2])?;

        if view_k >= u32::from(rt_sites::RTAS_VIEWS) {
            return Err(format!(
                "line {line_no}: view index {view_k} exceeds limit {} (t{}..)",
                rt_sites::RTAS_VIEWS,
                rt_sites::SLOT_RTAS
            ));
        }
        let root_param = u8::try_from(param_slot)
            .map_err(|_| format!("line {line_no}: root parameter {param_slot} out of u8 range"))?;
        if !table_dword.is_multiple_of(8) {
            return Err(format!(
                "line {line_no}: descriptor dword offset {table_dword} must be 8-dword aligned"
            ));
        }
        if decls
            .iter()
            .any(|existing: &RtasViewDecl| u32::from(existing.view_index) == view_k)
        {
            return Err(format!(
                "line {line_no}: duplicate RTAS view index {view_k}"
            ));
        }
        decls.push(RtasViewDecl {
            view_index: view_k as u8,
            root_param,
            table_dword,
            needs_positions,
        });
    }

    if decls.is_empty() {
        return Err(".views file must declare at least one RTAS view".to_owned());
    }
    Ok((decls, heap_flag))
}

fn parse_interface_sidecar(path: &Path) -> Result<StandaloneInterface, String> {
    let content = std::fs::read_to_string(path).map_err(|err| format!("read failed: {err}"))?;
    let mut iface = StandaloneInterface::default();

    for (line_idx, raw_line) in content.lines().enumerate() {
        let trimmed = raw_line.split('#').next().unwrap_or_default().trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_no = line_idx + 1;
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens.as_slice() {
            ["user", idx_str, "group-base"] => {
                let ud_idx = u32::from_str_radix(idx_str, 10)
                    .map_err(|_| format!("line {line_no}: invalid user-data index '{idx_str}'"))?;
                if iface.group_base_ud.replace(ud_idx).is_some() {
                    return Err(format!(
                        "line {line_no}: duplicate group-base user-data entry"
                    ));
                }
            }
            ["strides"] => {
                iface.bind_strides = true;
            }
            ["sampler", slot_str, rest @ ..] if rest.len() == 4 || rest.len() == 5 => {
                let slot_idx = usize::from_str_radix(slot_str, 10)
                    .map_err(|_| format!("line {line_no}: invalid sampler index '{slot_str}'"))?;
                if slot_idx != iface.immediate_samplers.len() {
                    return Err(format!(
                        "line {line_no}: sampler index {slot_idx} out of order (expected s{})",
                        iface.immediate_samplers.len()
                    ));
                }
                let is_compare = match rest.get(4).copied() {
                    None => false,
                    Some("compare") => true,
                    Some(other) => {
                        return Err(format!(
                            "line {line_no}: unexpected sampler qualifier '{other}' (expected 'compare')"
                        ));
                    }
                };
                let mut raw_words = [0u32; 4];
                for (w_idx, token) in rest[..4].iter().enumerate() {
                    let stripped = token
                        .strip_prefix("0x")
                        .or_else(|| token.strip_prefix("0X"))
                        .unwrap_or(token);
                    raw_words[w_idx] = u32::from_str_radix(stripped, 16).map_err(|_| {
                        format!("line {line_no}: invalid hex sampler word '{token}'")
                    })?;
                }
                iface.immediate_samplers.push((raw_words, is_compare));
            }
            _ => {
                return Err(format!(
                    "line {line_no}: unrecognized .interface directive '{trimmed}'"
                ));
            }
        }
    }
    Ok(iface)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShadowCascadeMode {
    DefaultO3,
    SidecarOd,
    SkipReplacement,
}

/// Chooses how `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) is loaded:
/// - NVIDIA Blackwell on drivers `616.00..621.00` hits `ptxas` OOM on `-O3` and selects `-Od`
///   (falling back to skipping replacement if `nvidia-od/` is missing).
/// - Non-Blackwell NVIDIA and other vendors retain `-O3`.
/// - `PEGASUS_NVIDIA_SHADOW_REPLACE` overrides (`1`/`o3`/`on`, `od`, or `0`/`off`/`skip`).
fn select_shadow_cascade_mode(
    hash_hex: &str,
    stage_tag: &str,
    override_env: Option<&str>,
    nv_driver: Option<u32>,
    blackwell_gpu: bool,
    od_available: bool,
) -> ShadowCascadeMode {
    if stage_tag != "compute" || hash_hex != SHADOW_TILED_CASCADES_HASH {
        return ShadowCascadeMode::DefaultO3;
    }
    if let Some(raw) = override_env {
        let token = raw.trim();
        if token.eq_ignore_ascii_case("1")
            || token.eq_ignore_ascii_case("o3")
            || token.eq_ignore_ascii_case("on")
        {
            return ShadowCascadeMode::DefaultO3;
        }
        if token.eq_ignore_ascii_case("od") {
            return if od_available {
                ShadowCascadeMode::SidecarOd
            } else {
                ShadowCascadeMode::DefaultO3
            };
        }
        if token.eq_ignore_ascii_case("0")
            || token.eq_ignore_ascii_case("off")
            || token.eq_ignore_ascii_case("skip")
        {
            return ShadowCascadeMode::SkipReplacement;
        }
    }
    if blackwell_gpu && nv_driver.is_some_and(|ver| (61600..62100).contains(&ver)) {
        return if od_available {
            ShadowCascadeMode::SidecarOd
        } else {
            ShadowCascadeMode::SkipReplacement
        };
    }
    ShadowCascadeMode::DefaultO3
}

/// Selects the descriptor-heap-matched binary from `pair` for `probed_heap_limit`.
///
/// Fails closed (`Err`) on `2,097,152`-view hosts if the `heap-2097152/` sidecar is absent,
/// and on any unrecognized non-zero view limit, preventing out-of-bounds heap indexing.
fn select_heap_binary(
    pair: &HeapVariantPair,
    probed_heap_limit: u32,
) -> Result<(&ReplacementBinary, &'static str), String> {
    match probed_heap_limit {
        0 | LIMIT_PORTABLE_1M => Ok((&pair.portable_1m, "1000000")),
        LIMIT_UNCAPPED_2M => match pair.uncapped_2m.as_ref() {
            Some(bin_2m) => Ok((bin_2m, "2097152")),
            None => Err(format!(
                "host requires 2,097,152-view heap (limit {probed_heap_limit}), but heap-2097152 sidecar for {} is absent",
                pair.portable_1m.disk_path.display()
            )),
        },
        unexpected => Err(format!(
            "unsupported host view heap limit {unexpected} (replacements support 1,000,000 or 2,097,152 views)"
        )),
    }
}

fn binding_is_declared(shader: &HostShader, binding: &PsvResourceBinding, reg: u32) -> bool {
    let matches_root_slot = |slots: &[u8]| {
        binding.reg_space == ROOT_CBV_SPACE
            && u8::try_from(reg).is_ok_and(|slot_u8| slots.contains(&slot_u8))
    };
    match binding.res_type {
        1 => binding.reg_space == SAMPLER_SPACE && (reg as usize) < shader.static_samplers.len(),
        2 => {
            (binding.reg_space == USER_DATA_SPACE && reg == 0 && shader.user_data_dwords() > 0)
                || matches_root_slot(&shader.root_cbvs)
        }
        4 => {
            matches_root_slot(&shader.root_srvs)
                && u8::try_from(reg).is_ok_and(rt_sites::is_rtas_slot) == binding.is_rtas
        }
        7 => matches_root_slot(&shader.root_uavs),
        _ => false,
    }
}

fn format_host_interface(shader: &HostShader) -> String {
    let fmt_u8s = |vals: &[u8]| vals.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let ud_items: Vec<String> = shader
        .user_data
        .iter()
        .map(|entry| {
            format!(
                "{}:{}/{:?}/{}",
                entry.index, entry.slot, entry.root, entry.dword
            )
        })
        .collect();
    let ud_summary = ud_items.join(" ");
    let (rtas_slots, raw_srv_slots): (Vec<u8>, Vec<u8>) = shader
        .root_srvs
        .iter()
        .copied()
        .partition(|&slot| rt_sites::is_rtas_slot(slot));
    format!(
        "user_data=b0:space0({} dwords)[{ud_summary}] cbv=[{}] srv=[{}] rtas=[{}] uav=[{}] samplers=s0..s{}",
        shader.user_data_dwords(),
        fmt_u8s(&shader.root_cbvs),
        fmt_u8s(&raw_srv_slots),
        fmt_u8s(&rtas_slots),
        fmt_u8s(&shader.root_uavs),
        shader.static_samplers.len() as i64 - 1,
    )
}

fn format_rtas_views(decls: &[RtasViewDecl]) -> String {
    if decls.is_empty() {
        return "none".to_owned();
    }
    let formatted: Vec<String> = decls
        .iter()
        .map(|d| {
            let pos_suffix = if d.needs_positions {
                format!(
                    "+positions(u{},u{})",
                    crate::rt::SLOT_INSTANCES + d.view_index,
                    crate::rt::SLOT_POOL
                )
            } else {
                String::new()
            };
            format!(
                "t{}={}/{}{pos_suffix}",
                rt_sites::SLOT_RTAS + d.view_index,
                d.root_param,
                d.table_dword
            )
        })
        .collect();
    formatted.join(" ")
}

fn binary_binds_position_pool(bin: &ReplacementBinary) -> bool {
    let pool_reg = u32::from(crate::rt::SLOT_POOL);
    bin.psv_bindings.iter().any(|b| {
        b.res_type == 7
            && b.reg_space == ROOT_CBV_SPACE
            && (b.reg_lo..=b.reg_hi).contains(&pool_reg)
    })
}

fn fnv1_64(data: &[u8]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64;
    for &byte in data {
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(byte);
    }
    acc
}

fn augment_with_rtas_views(
    base: &HostShader,
    decls: &[RtasViewDecl],
) -> Result<HostShader, String> {
    let mut augmented = base.clone();
    for decl in decls {
        let root_kind = RootType::Other(rt_sites::USER_RTAS + u32::from(decl.view_index));
        if let Some(existing) = base.user_data.iter().find(|entry| entry.root == root_kind) {
            if (existing.slot, existing.dword) != (decl.root_param, decl.table_dword) {
                return Err(format!(
                    "RTAS view {} mismatch: .views specifies param {}/dword {}, translation uses param {}/dword {}",
                    decl.view_index,
                    decl.root_param,
                    decl.table_dword,
                    existing.slot,
                    existing.dword
                ));
            }
        } else {
            let next_ud = augmented
                .user_data
                .iter()
                .map(|entry| entry.index + 1)
                .max()
                .unwrap_or(0);
            augmented.user_data.push(UserData {
                index: next_ud,
                slot: decl.root_param,
                root: root_kind,
                dword: decl.table_dword,
            });
        }

        let rtas_slot = rt_sites::SLOT_RTAS + decl.view_index;
        if !augmented.root_srvs.contains(&rtas_slot) {
            augmented.root_srvs.push(rtas_slot);
        }
        if decl.needs_positions {
            let extra_uavs = [
                crate::rt::SLOT_INSTANCES + decl.view_index,
                crate::rt::SLOT_POOL,
                rt_sites::SLOT_RT_COUNTS,
            ];
            for uav_slot in extra_uavs {
                if !augmented.root_uavs.contains(&uav_slot) {
                    augmented.root_uavs.push(uav_slot);
                }
            }
        }
    }
    Ok(augmented)
}

/// Swaps `shader.dxil` with the pre-built `full-rt/` dual-heap variant for
/// `(hash_hex, stage_tag)` without mutating global replacement stats or boot-time
/// `fullrt` state. Used on demand by live Section 4.5 Omnissiah RT plug-ins.
///
/// Honors host `1M`/`2M` descriptor-heap limits via [`select_heap_binary`] and
/// fails closed (`None`) if the catalog is uninitialized, the `full-rt/` variant
/// is absent, the host `heap-2097152/` sidecar is missing, or PSV0 bindings mismatch.
pub(crate) fn apply_full_rt_variant(
    hash_hex: &str,
    stage_tag: &str,
    shader: &mut HostShader,
) -> Option<&'static Path> {
    let catalog = CATALOG.get()?.as_ref().ok()?;
    let canonical_stage = STAGE_SPECS.iter().find(|(_, name)| *name == stage_tag)?.1;
    let digest = ProgramDigest::from_hex(hash_hex)?;
    let bundle = catalog.get(&(digest, canonical_stage))?;
    let full_pair = bundle.full_rt_pair.as_ref()?;

    let probed_limit = pegasus_shader::emit::view_heap_limit();
    let (binary, heap_tag) = match select_heap_binary(full_pair, probed_limit) {
        Ok(selected) => selected,
        Err(reason) => {
            tracing::warn!(
                hash = hash_hex,
                stage = stage_tag,
                file_path = %full_pair.portable_1m.disk_path.display(),
                probed_limit,
                reason = %reason,
                "omnissiah rt plugin: refused full-rt variant for host heap layout; keeping stock"
            );
            return None;
        }
    };

    let updated = match augment_with_rtas_views(shader, &bundle.rtas_views) {
        Ok(next_shader) => next_shader,
        Err(reason) => {
            tracing::warn!(
                hash = hash_hex,
                stage = stage_tag,
                file_path = %binary.disk_path.display(),
                reason = %reason,
                "omnissiah rt plugin: refused full-rt variant due to RTAS view mismatch; keeping stock"
            );
            return None;
        }
    };

    let bad_binding = binary.psv_bindings.iter().find(|b| {
        let invalid_range = b.reg_hi < b.reg_lo || b.reg_hi - b.reg_lo >= 256;
        invalid_range || (b.reg_lo..=b.reg_hi).any(|reg| !binding_is_declared(&updated, b, reg))
    });
    if let Some(binding) = bad_binding {
        tracing::warn!(
            hash = hash_hex,
            stage = stage_tag,
            file_path = %binary.disk_path.display(),
            undeclared = %binding,
            declared = %format_host_interface(&updated),
            "omnissiah rt plugin: refused full-rt variant with undeclared binding; keeping stock"
        );
        return None;
    }

    *shader = updated;
    shader.dxil = binary.dxil_bytes.clone();
    shader.half_views.clear();
    shader.half_accesses = 0;
    shader.lds_meetings = [0, 0];
    shader.promoted.clear();

    let table_slots: BTreeSet<(u8, u32)> = shader
        .user_data
        .iter()
        .filter(|entry| entry.root == RootType::Table)
        .map(|entry| (entry.slot, pegasus_shader::emit::EVERY_ENTRY))
        .collect();
    shader.slot_views = table_slots.into_iter().collect();

    tracing::info!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %binary.disk_path.display(),
        heap_variant = heap_tag,
        bytes = binary.dxil_bytes.len(),
        "omnissiah rt plugin: bound live full-rt dual-heap variant"
    );
    Some(binary.disk_path.as_path())
}

/// Returns true when a validated replacement bundle exists for `(hash_hex, stage_tag)`.
/// Pure read-only lookup used before translation so replacement targets stay on the
/// baseline (`space0`/`space1`) ABI.
pub(crate) fn has_candidate(hash_hex: &str, stage_tag: &str) -> bool {
    lookup_bundle(hash_hex, stage_tag).is_some()
}

/// Swaps `shader.dxil` with the validated replacement binary for `(hash_hex, stage_tag)`,
/// augmenting `shader`'s interface with any declared `.views` RTAS bindings.
pub fn apply(hash_hex: &str, stage_tag: &str, shader: &mut HostShader) -> Option<&'static Path> {
    let bundle = lookup_bundle(hash_hex, stage_tag)?;

    let active_pair = if crate::fullrt::replacements()
        && let Some(full_pair) = bundle.full_rt_pair.as_ref()
    {
        crate::fullrt::twinned();
        full_pair
    } else if rt_counts_on()
        && let Some(cnt_pair) = bundle.counting_pair.as_ref()
    {
        cnt_pair
    } else if crate::agility12::var_lds_cs_on()
        && let Some(lds_pair) = bundle.var_lds_pair.as_ref()
    {
        lds_pair
    } else {
        &bundle.default_pair
    };

    // Only apply Blackwell shadow cascade `-Od` override when using the default pair
    // (or when an `nvidia-od` pair exists beside it).
    let chosen_pair = if stage_tag == "compute" && hash_hex == SHADOW_TILED_CASCADES_HASH {
        let env_override = pegasus_core::env::var("PEGASUS_NVIDIA_SHADOW_REPLACE").ok();
        let host_ref = crate::host::host();
        let nv_driver = host_ref.and_then(|h| h.nv_driver());
        let blackwell_gpu = host_ref.is_some_and(|h| h.on_blackwell());
        let od_pair = bundle.nvidia_od_pair.as_ref();
        match select_shadow_cascade_mode(
            hash_hex,
            stage_tag,
            env_override.as_deref(),
            nv_driver,
            blackwell_gpu,
            od_pair.is_some(),
        ) {
            ShadowCascadeMode::SkipReplacement => {
                if let Some(ver) = nv_driver {
                    tracing::warn!(
                        hash = hash_hex,
                        driver = format_args!("{}.{:02}", ver / 100, ver % 100),
                        "skipping 191ecaed66eea3b1 replacement on Blackwell 616-620 (nvidia-od sidecar missing; set PEGASUS_NVIDIA_SHADOW_REPLACE=1 to override)"
                    );
                } else {
                    tracing::warn!(
                        hash = hash_hex,
                        "skipping 191ecaed66eea3b1 replacement via PEGASUS_NVIDIA_SHADOW_REPLACE"
                    );
                }
                return None;
            }
            ShadowCascadeMode::SidecarOd => {
                let drv_str = nv_driver.map_or_else(
                    || "override".to_owned(),
                    |v| format!("{}.{:02}", v / 100, v % 100),
                );
                tracing::info!(
                    hash = hash_hex,
                    driver = %drv_str,
                    "selecting nvidia-od replacement for 191ecaed66eea3b1 to prevent Blackwell ptxas OOM"
                );
                od_pair?
            }
            ShadowCascadeMode::DefaultO3 => {
                let asked_od = env_override
                    .as_deref()
                    .is_some_and(|raw| raw.trim().eq_ignore_ascii_case("od"));
                if asked_od && od_pair.is_none() {
                    tracing::warn!(
                        hash = hash_hex,
                        stage = stage_tag,
                        "PEGASUS_NVIDIA_SHADOW_REPLACE=od requested without nvidia-od sidecar; using default build"
                    );
                }
                active_pair
            }
        }
    } else {
        active_pair
    };

    let probed_limit = pegasus_shader::emit::view_heap_limit();
    let (binary, heap_tag) = match select_heap_binary(chosen_pair, probed_limit) {
        Ok(selected) => selected,
        Err(reason) => {
            STAT_REFUSED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                hash = hash_hex,
                stage = stage_tag,
                file_path = %chosen_pair.portable_1m.disk_path.display(),
                probed_limit,
                reason = %reason,
                "refused shader replacement for host heap layout; using translation"
            );
            return None;
        }
    };

    let updated = match augment_with_rtas_views(shader, &bundle.rtas_views) {
        Ok(next_shader) => next_shader,
        Err(reason) => {
            STAT_REFUSED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                hash = hash_hex,
                stage = stage_tag,
                file_path = %binary.disk_path.display(),
                reason = %reason,
                "refused shader replacement due to RTAS view mismatch; using translation"
            );
            return None;
        }
    };

    let bad_binding = binary.psv_bindings.iter().find(|b| {
        let invalid_range = b.reg_hi < b.reg_lo || b.reg_hi - b.reg_lo >= 256;
        invalid_range || (b.reg_lo..=b.reg_hi).any(|reg| !binding_is_declared(&updated, b, reg))
    });
    if let Some(binding) = bad_binding {
        STAT_REFUSED.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            hash = hash_hex,
            stage = stage_tag,
            file_path = %binary.disk_path.display(),
            undeclared = %binding,
            declared = %format_host_interface(&updated),
            "refused shader replacement with undeclared binding; using translation"
        );
        return None;
    }

    *shader = updated;
    shader.dxil = binary.dxil_bytes.clone();
    shader.half_views.clear();
    shader.half_accesses = 0;
    shader.lds_meetings = [0, 0];
    shader.promoted.clear();

    let table_slots: BTreeSet<(u8, u32)> = shader
        .user_data
        .iter()
        .filter(|entry| entry.root == RootType::Table)
        .map(|entry| (entry.slot, pegasus_shader::emit::EVERY_ENTRY))
        .collect();
    shader.slot_views = table_slots.into_iter().collect();

    STAT_REPLACED.fetch_add(1, Ordering::Relaxed);
    if bundle.uses_heap_rtas {
        let digest = ProgramDigest::from_hex(hash_hex).expect("validated hash");
        let mut active = ACTIVE_HEAP_RTAS_PROGRAMS
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if !active.contains(&digest) {
            active.push(digest);
        }
    }

    tracing::info!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %binary.disk_path.display(),
        heap_variant = heap_tag,
        bytes = binary.dxil_bytes.len(),
        blake3 = %&blake3::hash(&binary.dxil_bytes).to_hex()[..16],
        fnv1 = format_args!("{:016x}", fnv1_64(&binary.dxil_bytes)),
        digest_patched = binary.recomputed_hash,
        rtas_views = %format_rtas_views(&bundle.rtas_views),
        heap_rtas = bundle.uses_heap_rtas,
        reads_positions = binary_binds_position_pool(binary),
        iface = %format_host_interface(shader),
        "applied shader replacement"
    );
    Some(binary.disk_path.as_path())
}

/// Notes that a console program failed translation when a replacement exists without `.interface`.
pub fn untranslated(hash_hex: &str, stage_tag: &str) {
    let Some(bundle) = lookup_bundle(hash_hex, stage_tag) else {
        return;
    };
    if bundle.standalone_iface.is_some() {
        return;
    }
    STAT_UNTRANSLATED.fetch_add(1, Ordering::Relaxed);
    tracing::warn!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %bundle.default_pair.portable_1m.disk_path.display(),
        "replacement unused because base shader failed translation and has no .interface sidecar"
    );
}

/// Synthesizes a `HostShader` interface directly from the console layout and `.interface`
/// sidecar for an untranslatable shader program.
pub fn without_translation(
    hash_hex: &str,
    stage_tag: &str,
    console_prog: &NativeProgram,
) -> Option<HostShader> {
    let bundle = lookup_bundle(hash_hex, stage_tag)?;
    let spec = bundle.standalone_iface.as_ref()?;
    let log_refusal = |reason: String| -> Option<HostShader> {
        STAT_REFUSED.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            hash = hash_hex,
            stage = stage_tag,
            file_path = %bundle.default_pair.portable_1m.disk_path.display(),
            reason = %reason,
            "refused standalone .interface replacement"
        );
        None
    };

    if pegasus_shader::spill::is_spilled(console_prog) {
        return log_refusal("untranslatable program has a spilled user-data table".to_owned());
    }

    let mut shader = HostShader {
        stage: console_prog.stage,
        dxil: Vec::default(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::default(),
        half_accesses: 0u32,
        lds_meetings: [0, 0],
        constant_reads: Vec::default(),
        slot_views: Vec::default(),
        promoted: Vec::new(),
        writes_resource_heap: false,
    };

    for param in &console_prog.layout {
        match param.root {
            RootType::Table | RootType::Constants => {
                for dword in 0..param.sgprs.max(1) {
                    let ud_idx = u32::from(param.user_data) + dword;
                    if !shader.user_data.iter().any(|entry| entry.index == ud_idx) {
                        shader.user_data.push(UserData {
                            index: ud_idx,
                            slot: param.slot,
                            root: param.root,
                            dword,
                        });
                    }
                }
            }
            RootType::Descriptor => {
                let used_kinds: Vec<ResourceType> = console_prog
                    .used
                    .iter()
                    .filter(|u| u.slot == param.slot && u.root == param.root)
                    .map(|u| u.kind)
                    .collect();
                let target_list = match used_kinds.first().copied() {
                    Some(ResourceType::Cbv) => &mut shader.root_cbvs,
                    Some(ResourceType::Srv) => &mut shader.root_srvs,
                    Some(ResourceType::Uav) => &mut shader.root_uavs,
                    _ => {
                        return log_refusal(format!(
                            "root descriptor param {} has unsupported resource kinds {used_kinds:?}",
                            param.slot
                        ));
                    }
                };
                if !target_list.contains(&param.slot) {
                    target_list.push(param.slot);
                }
            }
            RootType::ResourceHeap | RootType::SamplerHeap | RootType::ImmediateSampler => {}
            RootType::Other(unknown) => {
                return log_refusal(format!("unsupported layout root parameter kind {unknown}"));
            }
        }
    }

    let has_table_views = console_prog
        .used
        .iter()
        .any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if has_table_views {
        shader.root_srvs.push(SLOT_TABLES);
    }
    if spec.bind_strides {
        shader.root_srvs.push(SLOT_STRIDES);
    }
    if has_table_views || spec.bind_strides {
        shader.root_srvs.push(SLOT_SHIFTS);
    }

    if let Some(ud_idx) = spec.group_base_ud {
        if shader.user_data.iter().any(|entry| entry.index == ud_idx) {
            return log_refusal(format!(
                "group-base user-data index {ud_idx} collides with console layout"
            ));
        }
        shader.user_data.push(UserData {
            index: ud_idx,
            slot: 0,
            root: RootType::Other(USER_GROUP_BASE),
            dword: 0,
        });
    }

    for &(raw_words, is_compare) in &spec.immediate_samplers {
        let mut samp = StaticSampler::from_words(raw_words);
        if is_compare {
            samp.filter |= 0x80;
        }
        shader.samplers.push(raw_words);
        shader.static_samplers.push(samp);
    }

    shader.user_data.sort_by_key(|entry| entry.index);
    STAT_STANDALONE.fetch_add(1, Ordering::Relaxed);
    tracing::debug!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %bundle.default_pair.portable_1m.disk_path.display(),
        iface = %format_host_interface(&shader),
        "built standalone HostShader interface from .interface sidecar"
    );
    Some(shader)
}

/// Returns whether the active replacement for `hash_hex` accesses RTAS descriptors from the view heap.
pub fn heap_structures(hash_hex: &str) -> bool {
    ProgramDigest::from_hex(hash_hex).is_some_and(|digest| {
        ACTIVE_HEAP_RTAS_PROGRAMS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&digest)
    })
}

/// Returns `[replaced, refused, untranslated]` counts since process startup.
#[inline]
pub fn override_counts() -> [u64; 3] {
    [
        STAT_REPLACED.load(Ordering::Relaxed),
        STAT_REFUSED.load(Ordering::Relaxed),
        STAT_UNTRANSLATED.load(Ordering::Relaxed),
    ]
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn log_report() {
    let totals = override_counts();
    let standalone = STAT_STANDALONE.load(Ordering::Relaxed);
    tracing::debug!(
        replaced_count = totals[0],
        standalone_count = standalone,
        refused_count = totals[1],
        untranslated_count = totals[2],
        "shader_replace totals"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_binary(name: &str) -> ReplacementBinary {
        ReplacementBinary {
            disk_path: PathBuf::from(name),
            dxil_bytes: Vec::new(),
            recomputed_hash: false,
            psv_bindings: Vec::new(),
        }
    }

    fn mock_pair(base: &str, sidecar_2m: Option<&str>) -> HeapVariantPair {
        HeapVariantPair {
            portable_1m: mock_binary(base),
            uncapped_2m: sidecar_2m.map(mock_binary),
        }
    }

    #[test]
    fn program_digest_validates_lowercase_16_hex_digits() {
        assert_eq!(
            std::mem::size_of::<ProgramDigest>(),
            std::mem::size_of::<u64>()
        );
        let parsed = ProgramDigest::from_hex(SHADOW_TILED_CASCADES_HASH).expect("valid hex");
        assert_eq!(parsed.0, 0x191ecaed66eea3b1);

        assert!(ProgramDigest::from_hex("191ECAED66EEA3B1").is_none());
        assert!(ProgramDigest::from_hex("191ecaed66eea3").is_none());
        assert!(ProgramDigest::from_hex("191ecaed66eea3bz").is_none());
        assert!(ProgramDigest::from_hex("191ecaed66eea3bZ").is_none());

        let (key_digest, stage_str, kind) =
            parse_filename_key("191ecaed66eea3b1.compute.dxil", ".dxil").expect("valid filename");
        assert_eq!(key_digest, parsed);
        assert_eq!(stage_str, "compute");
        assert_eq!(kind, ShaderKind::Compute);
        assert!(parse_filename_key("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
    }

    #[test]
    fn shadow_cascade_policy_targets_blackwell_driver_window_and_env_overrides() {
        let h = SHADOW_TILED_CASCADES_HASH;
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", None, Some(61742), false, true),
            ShadowCascadeMode::DefaultO3
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", None, Some(61692), false, false),
            ShadowCascadeMode::DefaultO3
        );

        for drv in [61656u32, 61664, 61692, 61714] {
            assert_eq!(
                select_shadow_cascade_mode(h, "compute", None, Some(drv), true, true),
                ShadowCascadeMode::SidecarOd
            );
            assert_eq!(
                select_shadow_cascade_mode(h, "compute", None, Some(drv), true, false),
                ShadowCascadeMode::SkipReplacement
            );
        }

        assert_eq!(
            select_shadow_cascade_mode(h, "compute", None, Some(62147), true, true),
            ShadowCascadeMode::DefaultO3
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", None, None, true, true),
            ShadowCascadeMode::DefaultO3
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", Some("1"), Some(61664), true, true),
            ShadowCascadeMode::DefaultO3
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", Some("o3"), Some(61664), true, true),
            ShadowCascadeMode::DefaultO3
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", Some("od"), Some(61742), false, true),
            ShadowCascadeMode::SidecarOd
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", Some("od"), Some(61742), false, false),
            ShadowCascadeMode::DefaultO3
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", Some("0"), Some(61742), false, true),
            ShadowCascadeMode::SkipReplacement
        );
        assert_eq!(
            select_shadow_cascade_mode(h, "compute", Some("off"), Some(62147), true, true),
            ShadowCascadeMode::SkipReplacement
        );
        assert_eq!(
            select_shadow_cascade_mode(
                "07c93bfb77fecebb",
                "compute",
                Some("0"),
                Some(61664),
                true,
                true
            ),
            ShadowCascadeMode::DefaultO3
        );
    }

    #[test]
    fn dual_heap_selector_matches_1m_and_2m_and_fails_closed() {
        let pairs = [
            mock_pair("base.dxil", Some("heap-2097152/base.dxil")),
            mock_pair("full-rt/base.dxil", Some("full-rt/heap-2097152/base.dxil")),
            mock_pair("counts/base.dxil", Some("counts/heap-2097152/base.dxil")),
            mock_pair(
                "no-local-exposure/base.dxil",
                Some("no-local-exposure/heap-2097152/base.dxil"),
            ),
            mock_pair(
                "nvidia-od/base.dxil",
                Some("nvidia-od/heap-2097152/base.dxil"),
            ),
        ];

        for pair in &pairs {
            let (b0, tag0) = select_heap_binary(pair, 0).expect("unprobed defaults to 1M");
            assert_eq!(b0.disk_path, pair.portable_1m.disk_path);
            assert_eq!(tag0, "1000000");

            let (b1, tag1) = select_heap_binary(pair, LIMIT_PORTABLE_1M).expect("1M match");
            assert_eq!(b1.disk_path, pair.portable_1m.disk_path);
            assert_eq!(tag1, "1000000");

            let (b2, tag2) = select_heap_binary(pair, LIMIT_UNCAPPED_2M).expect("2M match");
            assert_eq!(
                b2.disk_path,
                pair.uncapped_2m.as_ref().expect("has 2M").disk_path
            );
            assert_eq!(tag2, "2097152");
        }

        // Missing heap-2097152 sidecar MUST fail closed on 2M heaps (never bind 1M binary).
        let only_1m = mock_pair("missing2m.dxil", None);
        assert!(select_heap_binary(&only_1m, LIMIT_PORTABLE_1M).is_ok());
        let err_2m = select_heap_binary(&only_1m, LIMIT_UNCAPPED_2M)
            .err()
            .expect("2M without sidecar must fail closed");
        assert!(
            err_2m.contains("heap-2097152"),
            "unexpected error: {err_2m}"
        );

        // Arbitrary unsupported non-zero heap limits also fail closed.
        let err_unknown = select_heap_binary(&pairs[0], 1_500_000)
            .err()
            .expect("unsupported heap limit must fail closed");
        assert!(
            err_unknown.contains("1500000"),
            "unexpected error: {err_unknown}"
        );
    }

    #[test]
    fn directory_fingerprint_sensitive_to_all_heap_2m_subdirs() {
        let fp_root =
            std::env::temp_dir().join(format!("pegasus_replace_fp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fp_root);
        std::fs::create_dir_all(&fp_root).unwrap();

        let mut last_fp = compute_directory_fingerprint(&fp_root, false);
        assert_ne!(last_fp, compute_directory_fingerprint(&fp_root, true));
        for subdir in [
            "heap-2097152",
            "nvidia-od/heap-2097152",
            "full-rt/heap-2097152",
            "counts/heap-2097152",
            "no-local-exposure/heap-2097152",
        ] {
            let sub_path = fp_root.join(subdir);
            std::fs::create_dir_all(&sub_path).unwrap();
            std::fs::write(
                sub_path.join("0000000000000001.compute.dxil"),
                subdir.as_bytes(),
            )
            .unwrap();
            let next_fp = compute_directory_fingerprint(&fp_root, false);
            assert_ne!(
                next_fp, last_fp,
                "fingerprint did not detect change in {subdir}"
            );
            last_fp = next_fp;
        }
        let _ = std::fs::remove_dir_all(&fp_root);
    }

    #[test]
    fn view_heap_layout_constants_align_with_host_descriptor_limits() {
        let cases = [
            (
                crate::descriptor::host::PORTABLE_VIEWS,
                999_999u32,
                606_782u32,
                606_783u32,
            ),
            (
                crate::descriptor::host::UNCAPPED_VIEWS,
                2_097_151u32,
                1_703_934u32,
                1_703_935u32,
            ),
        ];
        for (total_views, expect_null, expect_title_end, expect_heap_view) in cases {
            let null_idx = total_views - 1;
            let title_end = null_idx - 1 - (1 << 17) - (1 << 18);
            let heap_view_idx = title_end + 1;
            assert_eq!(null_idx, expect_null);
            assert_eq!(title_end, expect_title_end);
            assert_eq!(title_end, crate::descriptor::host::title_end(total_views));
            assert_eq!(heap_view_idx, expect_heap_view);
        }
    }

    #[test]
    fn no_hlsl_source_hardcodes_1m_heap_slot_literals() {
        let hlsl_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let mut scanned = 0usize;
        let forbidden_tokens = ["999999u", "606783u", "606782u"];

        for entry in std::fs::read_dir(&hlsl_root).expect("shaders/replace readable") {
            let file_path = entry.expect("dir entry").path();
            if !matches!(
                file_path.extension().and_then(ffi::OsStr::to_str),
                Some("hlsl" | "hlsli")
            ) {
                continue;
            }
            if file_path.file_name().and_then(ffi::OsStr::to_str) == Some("view_heap_layout.hlsli")
            {
                continue;
            }
            scanned += 1;
            let source_text = std::fs::read_to_string(&file_path).expect("read HLSL source");
            let mut inside_block_comment = false;

            for (line_idx, line) in source_text.lines().enumerate() {
                let stripped = strip_hlsl_comments(line, &mut inside_block_comment);
                for literal in forbidden_tokens {
                    for (pos, _) in stripped.match_indices(literal) {
                        let prev_byte = pos
                            .checked_sub(1)
                            .and_then(|k| stripped.as_bytes().get(k).copied());
                        let next_byte = stripped.as_bytes().get(pos + literal.len()).copied();
                        let touches_ident =
                            |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
                        assert!(
                            prev_byte.is_some_and(touches_ident)
                                || next_byte.is_some_and(touches_ident),
                            "{}:{}: hardcoded {literal} found outside view_heap_layout.hlsli",
                            file_path.display(),
                            line_idx + 1
                        );
                    }
                }
            }
        }
        assert!(
            scanned >= 90,
            "expected >= 90 HLSL files, scanned {scanned}"
        );
    }

    #[test]
    fn rt_counts_uav_references_remain_guarded_by_ifdef() {
        let hlsl_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let mut scanned = 0usize;
        let mut guarded_hits = 0usize;

        for entry in std::fs::read_dir(&hlsl_root).expect("shaders/replace readable") {
            let file_path = entry.expect("dir entry").path();
            if !matches!(
                file_path.extension().and_then(ffi::OsStr::to_str),
                Some("hlsl" | "hlsli")
            ) {
                continue;
            }
            scanned += 1;
            let source_text = std::fs::read_to_string(&file_path).expect("read HLSL source");
            let mut pp_depth = 0usize;
            let mut rt_counts_depths: Vec<usize> = Vec::new();

            for (line_idx, line) in source_text.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("#if") {
                    pp_depth += 1;
                    if code.split_whitespace().eq(["#ifdef", "RT_COUNTS"]) {
                        rt_counts_depths.push(pp_depth);
                    }
                } else if code.starts_with("#endif") {
                    if rt_counts_depths.last() == Some(&pp_depth) {
                        rt_counts_depths.pop();
                    }
                    pp_depth = pp_depth.saturating_sub(1);
                }
                if code.starts_with("//") {
                    continue;
                }
                if code.contains("register(u252, space1)") || code.contains("rt_counts.") {
                    assert!(
                        !rt_counts_depths.is_empty(),
                        "{}:{}: RT counter access outside #ifdef RT_COUNTS",
                        file_path.display(),
                        line_idx + 1
                    );
                    guarded_hits += 1;
                }
            }
        }
        assert!(scanned > 80, "expected > 80 HLSL files, scanned {scanned}");
        assert_eq!(guarded_hits, 12);
    }

    fn strip_hlsl_comments(line: &str, in_block: &mut bool) -> String {
        let raw = line.as_bytes();
        let mut out = String::with_capacity(line.len());
        let mut pos = 0usize;
        while pos < raw.len() {
            if *in_block {
                if pos + 1 < raw.len() && raw[pos] == b'*' && raw[pos + 1] == b'/' {
                    *in_block = false;
                    pos += 2;
                } else {
                    pos += 1;
                }
            } else if pos + 1 < raw.len() && raw[pos] == b'/' && raw[pos + 1] == b'/' {
                break;
            } else if pos + 1 < raw.len() && raw[pos] == b'/' && raw[pos + 1] == b'*' {
                *in_block = true;
                pos += 2;
            } else {
                out.push(raw[pos] as char);
                pos += 1;
            }
        }
        out
    }
}
