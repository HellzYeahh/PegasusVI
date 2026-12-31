//! Custom DXIL shader replacement catalog and dual-heap (`1M` / `2M`) selector.
//!
//! Replacement binaries live in a directory discovered once per process via
//! [`load_overrides`] (`PEGASUS_SHADER_REPLACE`, `<exe_dir>/shader-replace`, or
//! `<exe_dir>/../../shader-replace`). Each entry is keyed by
//! `<16-lowercase-hex>.<vertex|pixel|compute|mesh>.dxil` with optional sidecars:
//! - `.views`: RTAS root views, optional `positions` triangle-pool bindings, and
//!   optional `heap` view-heap RTAS flag.
//! - `.interface`: standalone binding layout for untranslatable console shaders.
//! - Variant folders: `heap-2097152/` (AMD / uncapped 2M view heap),
//!   `nvidia-od/` (Blackwell `ptxas` OOM fallback), `full-rt/`, `counts/`,
//!   and `var-lds/`, plus their `heap-2097152/` twins.
//!
//! Fail-closed heap policy: when the host probes a `2,097,152`-view heap
//! (AMD Windows / Linux RADV), [`pick_heap_variant`] requires the matching
//! `heap-2097152/` binary and returns `Err` if missing so a `1,000,000`-view
//! shader is never bound against a `2M` heap.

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

struct StageDescriptor {
    hw: HwStage,
    kind: ShaderKind,
    token: &'static str,
}

const STAGE_TABLE: [StageDescriptor; 4] = [
    StageDescriptor {
        hw: HwStage::Cs,
        kind: ShaderKind::Compute,
        token: "compute",
    },
    StageDescriptor {
        hw: HwStage::Ps,
        kind: ShaderKind::Pixel,
        token: "pixel",
    },
    StageDescriptor {
        hw: HwStage::Vs,
        kind: ShaderKind::Vertex,
        token: "vertex",
    },
    StageDescriptor {
        hw: HwStage::Ms,
        kind: ShaderKind::Mesh,
        token: "mesh",
    },
];

/// Every directory scanned when fingerprinting the replacement folder and loading variants.
const VARIANT_FOLDERS: [&str; 10] = [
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
];

const NULL_SLOT_1M: u32 = crate::descriptor::host::PORTABLE_VIEWS - 1;
const NULL_SLOT_2M: u32 = crate::descriptor::host::UNCAPPED_VIEWS - 1;
const PSV_RTAS_KIND: u32 = 16;
const SHADOW_CASCADES_DIGEST: &str = "191ecaed66eea3b1";

/// Maps a hardware shader stage to its replacement filename stage segment.
pub fn stage_name(hw_stage: HwStage) -> Option<&'static str> {
    STAGE_TABLE
        .iter()
        .find(|entry| entry.hw == hw_stage)
        .map(|entry| entry.token)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ShaderKeyHash(u64);

impl ShaderKeyHash {
    fn parse(hex: &str) -> Option<Self> {
        let bytes = hex.as_bytes();
        let valid_len = bytes.len() == 16;
        let all_lower_hex = bytes
            .iter()
            .all(|&c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
        if !valid_len || !all_lower_hex {
            return None;
        }
        u64::from_str_radix(hex, 16).ok().map(Self)
    }
}

#[derive(Debug, Clone, Copy)]
struct ReflectedBinding {
    kind: u32,
    space: u32,
    first_reg: u32,
    last_reg: u32,
    rtas: bool,
}

impl fmt::Display for ReflectedBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (reg_ch, label) = match self.kind {
            1 => ('s', "sampler"),
            2 => ('b', "CBV"),
            3 => ('t', "typed-srv"),
            4 if self.rtas => ('t', "rtas"),
            4 => ('t', "raw-srv"),
            5 => ('t', "structured-srv"),
            6 => ('u', "typed-uav"),
            7 => ('u', "raw-uav"),
            8 => ('u', "structured-uav"),
            9 => ('u', "counter-uav"),
            _ => ('?', "unknown-resource"),
        };
        write!(f, "{label} {reg_ch}{}", self.first_reg)?;
        if self.last_reg != self.first_reg {
            write!(f, "..{}", self.last_reg)?;
        }
        write!(f, " space{}", self.space)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RtasBindingSpec {
    slot_idx: u8,
    root_param: u8,
    dword_off: u32,
    wants_positions: bool,
}

#[derive(Debug, Clone, Default)]
struct SidecarInterface {
    group_base_slot: Option<u32>,
    needs_strides: bool,
    static_samplers: Vec<([u32; 4], bool)>,
}

struct VerifiedDxil {
    source_path: PathBuf,
    container_bytes: Vec<u8>,
    digest_repaired: bool,
    reflected: Vec<ReflectedBinding>,
}

struct DualHeapBinaries {
    heap_1m: VerifiedDxil,
    heap_2m: Option<VerifiedDxil>,
}

struct ShaderOverrideEntry {
    primary: DualHeapBinaries,
    nvidia_od: Option<DualHeapBinaries>,
    full_rt: Option<DualHeapBinaries>,
    rt_counts: Option<DualHeapBinaries>,
    var_lds: Option<DualHeapBinaries>,
    rtas_decls: Vec<RtasBindingSpec>,
    heap_rtas: bool,
    standalone: Option<SidecarInterface>,
}

type OverrideTable = HashMap<(ShaderKeyHash, &'static str), ShaderOverrideEntry>;

static OVERRIDE_CATALOG: OnceLock<Result<OverrideTable, String>> = OnceLock::new();
static FOLDER_FINGERPRINT: OnceLock<[u8; 32]> = OnceLock::new();

static COUNT_REPLACED: AtomicU64 = AtomicU64::new(0);
static COUNT_REFUSED: AtomicU64 = AtomicU64::new(0);
static COUNT_UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
static COUNT_STANDALONE: AtomicU64 = AtomicU64::new(0);

static HEAP_RTAS_USERS: Mutex<Vec<ShaderKeyHash>> = Mutex::new(Vec::new());

/// Returns `true` when `PEGASUS_RT_COUNTS` requests ray-counting shader variants.
#[inline]
pub(crate) fn rt_counts_on() -> bool {
    static RT_COUNTS_FLAG: OnceLock<bool> = OnceLock::new();
    *RT_COUNTS_FLAG.get_or_init(|| {
        let on = match pegasus_core::env::var("PEGASUS_RT_COUNTS") {
            Ok(v) => !matches!(v.trim(), "" | "0"),
            Err(_) => false,
        };
        if on {
            tracing::info!(
                "PEGASUS_RT_COUNTS active: loading RT counting shader variants (elevated GPU bus overhead)"
            );
        }
        on
    })
}

/// Computes a 32-byte Blake3 fingerprint of replacement settings and folder contents
/// used by `pipeline::manifest` to validate cached PSOs.
#[inline]
pub(crate) fn replacements_digest() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[
        u8::from(is_disabled_by_env()),
        u8::from(crate::agility12::var_lds_cs_on()),
    ]);
    match OVERRIDE_CATALOG.get() {
        None => {
            hasher.update(b"state:uninitialized");
        }
        Some(Err(msg)) => {
            hasher.update(b"state:error:");
            hasher.update(msg.as_bytes());
        }
        Some(Ok(_)) => {
            hasher.update(b"state:loaded:");
            let fp = FOLDER_FINGERPRINT
                .get()
                .map_or(&[0u8; 32][..], |arr| arr.as_slice());
            hasher.update(fp);
        }
    }
    *hasher.finalize().as_bytes()
}

fn hash_replacement_tree(root: &Path) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let mut write_lp = |chunk: &[u8]| {
        hasher.update(&(chunk.len() as u64).to_le_bytes());
        hasher.update(chunk);
    };

    write_lp(root.as_os_str().as_encoded_bytes());

    for folder in VARIANT_FOLDERS {
        let dir_path = if folder.is_empty() {
            PathBuf::from(root)
        } else {
            root.join(folder)
        };
        let mut names = Vec::new();
        if let Ok(entries_iter) = std::fs::read_dir(&dir_path) {
            for item in entries_iter.flatten() {
                if !item.path().is_file() {
                    continue;
                }
                let fname = item.file_name();
                if fname
                    .to_str()
                    .is_some_and(pegasus_core::retired_shaders::is_retired_replace_filename)
                {
                    continue;
                }
                names.push(fname);
            }
        }
        names.sort();
        write_lp(format!("{folder}|count={}", names.len()).as_bytes());
        for fname in names {
            write_lp(fname.as_encoded_bytes());
            match std::fs::read(dir_path.join(&fname)) {
                Ok(bytes) => write_lp(&bytes),
                Err(err) => write_lp(format!("io_err:{:?}", err.kind()).as_bytes()),
            }
        }
    }
    *hasher.finalize().as_bytes()
}

fn env_disables_replacements(raw: &str) -> bool {
    let tok = raw.trim();
    tok.eq_ignore_ascii_case("0")
        || tok.eq_ignore_ascii_case("off")
        || tok.eq_ignore_ascii_case("none")
}

fn is_disabled_by_env() -> bool {
    pegasus_core::env::var("PEGASUS_SHADER_REPLACE")
        .ok()
        .is_some_and(|v| env_disables_replacements(&v))
}

fn clean_env_path(val: &ffi::OsStr) -> Option<PathBuf> {
    let Some(utf8) = val.to_str() else {
        return Some(PathBuf::from(val));
    };
    let clean = utf8.trim();
    (!clean.is_empty()).then(|| PathBuf::from(clean))
}

fn locate_replace_root() -> Result<PathBuf, String> {
    if let Some(dir) =
        pegasus_core::env::var_os("PEGASUS_SHADER_REPLACE").and_then(|v| clean_env_path(&v))
    {
        return Ok(dir);
    }
    let exe = pegasus_core::runtime_exe_path().map_err(|err| {
        format!("unable to locate executable directory for shader-replace: {err}")
    })?;
    let exe_dir = exe.parent().unwrap_or_else(|| Path::new("."));
    let mut probes = vec![exe_dir.join("shader-replace")];
    if let Some(grandparent) = exe_dir.parent().and_then(Path::parent) {
        probes.push(grandparent.join("shader-replace"));
    }
    if let Some(found) = probes.iter().find(|cand| cand.is_dir()) {
        return Ok(found.clone());
    }
    let list: Vec<String> = probes.iter().map(|p| p.display().to_string()).collect();
    Err(format!(
        "shader-replace directory not found in [{}] (override with PEGASUS_SHADER_REPLACE=<dir>)",
        list.join(", ")
    ))
}

/// Loads and validates the shader replacement catalog once per process.
pub fn load_overrides() -> Result<(), String> {
    let state = OVERRIDE_CATALOG.get_or_init(|| {
        if is_disabled_by_env() {
            tracing::info!(
                "shader replacements disabled via PEGASUS_SHADER_REPLACE; using translated shaders exclusively"
            );
            return Ok(OverrideTable::new());
        }
        let root = locate_replace_root()?;
        let _ = FOLDER_FINGERPRINT.set(hash_replacement_tree(&root));
        scan_catalog(&root)
    });
    match state {
        Ok(_) => Ok(()),
        Err(err) => Err(err.clone()),
    }
}

fn active_catalog() -> &'static OverrideTable {
    OVERRIDE_CATALOG
        .get()
        .and_then(|res| res.as_ref().ok())
        .expect("shader_replace::load_overrides must succeed before querying replacements")
}

fn find_override(hash_hex: &str, stage_tag: &str) -> Option<&'static ShaderOverrideEntry> {
    let canonical = STAGE_TABLE
        .iter()
        .find(|s| s.token == stage_tag)
        .map(|s| s.token)?;
    let key = ShaderKeyHash::parse(hash_hex)?;
    active_catalog().get(&(key, canonical))
}

fn split_override_filename(
    filename: &str,
    suffix: &str,
) -> Option<(ShaderKeyHash, &'static str, ShaderKind)> {
    let stem = filename.strip_suffix(suffix)?;
    let (hex_part, stage_part) = stem.split_once('.')?;
    let key = ShaderKeyHash::parse(hex_part)?;
    let spec = STAGE_TABLE.iter().find(|s| s.token == stage_part)?;
    Some((key, spec.token, spec.kind))
}

struct CatalogScanOutcome {
    entries: OverrideTable,
    refused: u64,
    retired_ignored: u64,
    uncompiled_hlsl: u64,
}

fn scan_catalog(root: &Path) -> Result<OverrideTable, String> {
    let outcome = scan_catalog_dir(root)?;
    COUNT_REFUSED.fetch_add(outcome.refused, Ordering::Relaxed);
    if outcome.retired_ignored > 0 {
        tracing::info!(
            dir = %root.display(),
            retired_skipped = outcome.retired_ignored,
            "ignored retired v2.8.0 shader-replace files; using native compiled shaders"
        );
    }
    if outcome.entries.is_empty() && outcome.uncompiled_hlsl > 0 {
        return Err(format!(
            "shader-replace directory {} contains {} uncompiled .hlsl/.hlsli source file(s) and 0 compiled .dxil bundles; \
             stage compiled DXIL binaries from target/shader-replace/ (or set PEGASUS_SHADER_REPLACE=0 to disable overrides)",
            root.display(),
            outcome.uncompiled_hlsl
        ));
    }
    Ok(outcome.entries)
}

fn scan_catalog_dir(root: &Path) -> Result<CatalogScanOutcome, String> {
    let rd = std::fs::read_dir(root).map_err(|err| {
        format!(
            "failed reading shader-replace directory {}: {err}",
            root.display()
        )
    })?;

    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|ent| ent.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut dxil_files = Vec::new();
    let mut view_files = Vec::new();
    let mut iface_files = Vec::new();
    let mut retired_ignored = 0u64;
    let mut uncompiled_hlsl = 0u64;

    for path in files {
        let name = basename_utf8(&path);
        if pegasus_core::retired_shaders::is_retired_replace_filename(name) {
            retired_ignored += 1;
            continue;
        }
        match path.extension().and_then(ffi::OsStr::to_str) {
            Some("views") => view_files.push(path),
            Some("interface") => iface_files.push(path),
            Some(ext) if ext.eq_ignore_ascii_case("hlsl") || ext.eq_ignore_ascii_case("hlsli") => {
                uncompiled_hlsl += 1;
                dxil_files.push(path);
            }
            _ => dxil_files.push(path),
        }
    }

    let mut entries = OverrideTable::new();
    let mut refused = 0u64;

    for dxil_path in dxil_files {
        match verify_dxil_file(&dxil_path) {
            Ok((key, stage, bin_1m)) => {
                let fname = bin_1m
                    .source_path
                    .file_name()
                    .expect("verified file has basename")
                    .to_owned();
                let primary = load_heap_pair(root, "", &fname, bin_1m, &mut refused);
                let nvidia_od = load_mode_pair(root, "nvidia-od", &fname, &mut refused);
                let full_rt = load_mode_pair(root, "full-rt", &fname, &mut refused);
                let rt_counts = load_mode_pair(root, "counts", &fname, &mut refused);
                let var_lds = load_mode_pair(root, "var-lds", &fname, &mut refused);

                entries.insert(
                    (key, stage),
                    ShaderOverrideEntry {
                        primary,
                        nvidia_od,
                        full_rt,
                        rt_counts,
                        var_lds,
                        rtas_decls: Vec::new(),
                        heap_rtas: false,
                        standalone: None,
                    },
                );
            }
            Err(reason) => {
                refused += 1;
                tracing::warn!(
                    file_path = %dxil_path.display(),
                    reason = %reason,
                    "refused shader replacement file; falling back to translation"
                );
            }
        }
    }

    for views_path in view_files {
        let name = basename_utf8(&views_path);
        let status: Result<(), String> = (|| {
            let (key, stage, _) = split_override_filename(name, ".views").ok_or_else(|| {
                String::from(
                    "filename must match <16-lowercase-hex>.<vertex|pixel|compute|mesh>.views",
                )
            })?;
            let map_key = (key, stage);
            if !entries.contains_key(&map_key) {
                return Err(format!(
                    ".views sidecar lacks matching {:016x}.{stage}.dxil",
                    key.0
                ));
            }
            match read_views_file(&views_path) {
                Ok((decls, uses_heap)) => {
                    let item = entries.get_mut(&map_key).expect("entry present");
                    item.rtas_decls = decls;
                    item.heap_rtas = uses_heap;
                    Ok(())
                }
                Err(err) => {
                    let dropped = entries
                        .remove(&map_key)
                        .map(|e| e.primary.heap_1m.source_path.display().to_string())
                        .unwrap_or_default();
                    Err(format!(
                        "{err}; withdrawing companion replacement {dropped}"
                    ))
                }
            }
        })();
        if let Err(reason) = status {
            refused += 1;
            tracing::warn!(
                file_path = %views_path.display(),
                reason = %reason,
                "refused .views declaration; falling back to translation"
            );
        }
    }

    for iface_path in iface_files {
        let name = basename_utf8(&iface_path);
        let status: Result<(), String> = (|| {
            let (key, stage, _) = split_override_filename(name, ".interface").ok_or_else(|| {
                String::from(
                    "filename must match <16-lowercase-hex>.<vertex|pixel|compute|mesh>.interface",
                )
            })?;
            let map_key = (key, stage);
            if !entries.contains_key(&map_key) {
                return Err(format!(
                    ".interface sidecar lacks matching {:016x}.{stage}.dxil",
                    key.0
                ));
            }
            let parsed = read_interface_file(&iface_path)?;
            entries.get_mut(&map_key).expect("entry present").standalone = Some(parsed);
            Ok(())
        })();
        if let Err(reason) = status {
            refused += 1;
            tracing::warn!(
                file_path = %iface_path.display(),
                reason = %reason,
                "refused .interface declaration"
            );
        }
    }

    let heap_2m_pairs = entries
        .values()
        .filter(|e| e.primary.heap_2m.is_some())
        .count();
    let rtas_view_bundles = entries
        .values()
        .filter(|e| !e.rtas_decls.is_empty())
        .count();
    let standalone_interfaces = entries.values().filter(|e| e.standalone.is_some()).count();

    tracing::info!(
        dir = %root.display(),
        bundles = entries.len(),
        heap_2m_pairs,
        rtas_view_bundles,
        standalone_interfaces,
        refused,
        retired_skipped = retired_ignored,
        "loaded shader replacement catalog"
    );

    Ok(CatalogScanOutcome {
        entries,
        refused,
        retired_ignored,
        uncompiled_hlsl,
    })
}

fn load_single_variant(candidate: &Path, label: &str, refused: &mut u64) -> Option<VerifiedDxil> {
    if !candidate.is_file() {
        return None;
    }
    match verify_dxil_file(candidate) {
        Ok((_, _, bin)) => Some(bin),
        Err(reason) => {
            *refused += 1;
            tracing::warn!(
                file_path = %candidate.display(),
                variant = label,
                reason = %reason,
                "refused shader replacement variant"
            );
            None
        }
    }
}

fn load_heap_pair(
    root: &Path,
    subdir: &str,
    fname: &ffi::OsStr,
    heap_1m: VerifiedDxil,
    refused: &mut u64,
) -> DualHeapBinaries {
    let path_2m = if subdir.is_empty() {
        root.join("heap-2097152").join(fname)
    } else {
        root.join(subdir).join("heap-2097152").join(fname)
    };
    let tag = if subdir.is_empty() {
        "heap-2097152"
    } else {
        subdir
    };
    let heap_2m = load_single_variant(&path_2m, tag, refused);
    DualHeapBinaries { heap_1m, heap_2m }
}

fn load_mode_pair(
    root: &Path,
    subdir: &str,
    fname: &ffi::OsStr,
    refused: &mut u64,
) -> Option<DualHeapBinaries> {
    let path_1m = root.join(subdir).join(fname);
    let bin_1m = load_single_variant(&path_1m, subdir, refused)?;
    Some(load_heap_pair(root, subdir, fname, bin_1m, refused))
}

fn basename_utf8(path: &Path) -> &str {
    path.file_name().and_then(ffi::OsStr::to_str).unwrap_or("")
}

fn verify_dxil_file(path: &Path) -> Result<(ShaderKeyHash, &'static str, VerifiedDxil), String> {
    let fname = basename_utf8(path);
    let Some((key, stage, expected_kind)) = split_override_filename(fname, ".dxil") else {
        return Err(String::from(
            "expected filename <16-lowercase-hex>.<vertex|pixel|compute|mesh>.dxil",
        ));
    };

    let mut raw = std::fs::read(path).map_err(|err| format!("read failed: {err}"))?;
    let container =
        Container::parse(&raw).map_err(|err| format!("invalid DXBC container: {err}"))?;
    if container.size != raw.len() {
        return Err(format!(
            "file length {} mismatches container header size {}",
            raw.len(),
            container.size
        ));
    }

    let dxil_chunk = container
        .part(FourCC::DXIL)
        .ok_or_else(|| String::from("missing DXIL section in container"))?;
    let prog = DxilProgram::parse(dxil_chunk.data)
        .map_err(|err| format!("DXIL bitcode header invalid: {err}"))?;
    if prog.kind != expected_kind {
        return Err(format!(
            "container stage {:?} mismatches filename stage '{stage}'",
            prog.kind
        ));
    }
    if container.part(FourCC::RTS0).is_some() {
        return Err(String::from(
            "replacement must not embed an RTS0 root signature; root signature is derived from translation",
        ));
    }

    let reflected = parse_psv0_table(&container)?;
    let computed_hash = pegasus_shader::emit::container_digest(&raw);
    let digest_repaired = raw[4..20] != computed_hash;
    if digest_repaired {
        raw[4..20].copy_from_slice(&computed_hash);
    }

    Ok((
        key,
        stage,
        VerifiedDxil {
            source_path: PathBuf::from(path),
            container_bytes: raw,
            digest_repaired,
            reflected,
        },
    ))
}

fn parse_psv0_table(container: &Container) -> Result<Vec<ReflectedBinding>, String> {
    let section = container
        .part(FourCC::PSV0)
        .ok_or_else(|| String::from("container lacks PSV0 reflection section"))?;
    let bytes = section.data;

    let read_word = |off: usize| -> Result<u32, String> {
        let chunk = bytes
            .get(off..off + 4)
            .ok_or_else(|| String::from("PSV0 reflection section truncated"))?;
        Ok(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
    };

    let info_len = read_word(0)? as usize;
    let count = read_word(4 + info_len)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = read_word(8 + info_len)? as usize;
    if stride < 16 {
        return Err(format!("invalid PSV0 resource record stride: {stride}"));
    }

    let mut list = Vec::with_capacity(count);
    for i in 0..count {
        let pos = 12 + info_len + i * stride;
        let kind = read_word(pos)?;
        let space = read_word(pos + 4)?;
        let first_reg = read_word(pos + 8)?;
        let last_reg = read_word(pos + 12)?;
        let rtas = stride >= 24 && read_word(pos + 16)? == PSV_RTAS_KIND;
        list.push(ReflectedBinding {
            kind,
            space,
            first_reg,
            last_reg,
            rtas,
        });
    }
    Ok(list)
}

fn read_views_file(path: &Path) -> Result<(Vec<RtasBindingSpec>, bool), String> {
    let raw = std::fs::read_to_string(path).map_err(|err| format!("read failed: {err}"))?;
    let mut specs = Vec::new();
    let mut uses_heap = false;

    for (idx, line) in raw.lines().enumerate() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped == "heap" {
            uses_heap = true;
            continue;
        }
        let line_no = idx + 1;
        let mut cols: Vec<&str> = stripped.split_whitespace().collect();
        let wants_positions = cols.len() == 4 && cols[3] == "positions";
        if wants_positions {
            cols.pop();
        }
        if cols.len() != 3 {
            return Err(format!(
                "line {line_no}: expected `<view_index> <root_param> <dword> [positions]`"
            ));
        }
        let parse_u32 = |s: &str| {
            s.parse::<u32>()
                .map_err(|_| format!("line {line_no}: expected unsigned decimal integers"))
        };
        let slot_val = parse_u32(cols[0])?;
        let param_val = parse_u32(cols[1])?;
        let dword_off = parse_u32(cols[2])?;

        if slot_val >= u32::from(rt_sites::RTAS_VIEWS) {
            return Err(format!(
                "line {line_no}: view index {slot_val} exceeds limit {} (t{}..)",
                rt_sites::RTAS_VIEWS,
                rt_sites::SLOT_RTAS
            ));
        }
        let root_param = u8::try_from(param_val)
            .map_err(|_| format!("line {line_no}: root parameter {param_val} out of u8 range"))?;
        if !dword_off.is_multiple_of(8) {
            return Err(format!(
                "line {line_no}: descriptor dword offset {dword_off} must be 8-dword aligned"
            ));
        }
        if specs
            .iter()
            .any(|s: &RtasBindingSpec| u32::from(s.slot_idx) == slot_val)
        {
            return Err(format!(
                "line {line_no}: duplicate RTAS view index {slot_val}"
            ));
        }
        specs.push(RtasBindingSpec {
            slot_idx: slot_val as u8,
            root_param,
            dword_off,
            wants_positions,
        });
    }

    if specs.is_empty() {
        return Err(String::from(
            ".views file must declare at least one RTAS view",
        ));
    }
    Ok((specs, uses_heap))
}

fn read_interface_file(path: &Path) -> Result<SidecarInterface, String> {
    let raw = std::fs::read_to_string(path).map_err(|err| format!("read failed: {err}"))?;
    let mut iface = SidecarInterface::default();

    for (idx, line) in raw.lines().enumerate() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let parts: Vec<&str> = stripped.split_whitespace().collect();
        match parts.as_slice() {
            ["user", slot_s, "group-base"] => {
                let ud = slot_s
                    .parse::<u32>()
                    .map_err(|_| format!("line {line_no}: invalid user-data index '{slot_s}'"))?;
                if iface.group_base_slot.replace(ud).is_some() {
                    return Err(format!(
                        "line {line_no}: duplicate group-base user-data entry"
                    ));
                }
            }
            ["strides"] => iface.needs_strides = true,
            ["sampler", slot_s, words @ ..] if words.len() == 4 || words.len() == 5 => {
                let ord = slot_s
                    .parse::<usize>()
                    .map_err(|_| format!("line {line_no}: invalid sampler index '{slot_s}'"))?;
                if ord != iface.static_samplers.len() {
                    return Err(format!(
                        "line {line_no}: sampler index {ord} out of order (expected s{})",
                        iface.static_samplers.len()
                    ));
                }
                let cmp = match words.get(4).copied() {
                    None => false,
                    Some("compare") => true,
                    Some(bad) => {
                        return Err(format!(
                            "line {line_no}: unexpected sampler qualifier '{bad}' (expected 'compare')"
                        ));
                    }
                };
                let mut dwords = [0u32; 4];
                for (i, tok) in words[..4].iter().enumerate() {
                    let clean = tok
                        .strip_prefix("0x")
                        .or_else(|| tok.strip_prefix("0X"))
                        .unwrap_or(tok);
                    dwords[i] = u32::from_str_radix(clean, 16)
                        .map_err(|_| format!("line {line_no}: invalid hex sampler word '{tok}'"))?;
                }
                iface.static_samplers.push((dwords, cmp));
            }
            _ => {
                return Err(format!(
                    "line {line_no}: unrecognized .interface directive '{stripped}'"
                ));
            }
        }
    }
    Ok(iface)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CascadePolicy {
    UseOd,
    Skip,
    UseO3,
}

fn decide_shadow_cascade_policy(
    hash_hex: &str,
    stage_tag: &str,
    override_opt: Option<&str>,
    nv_driver: Option<u32>,
    blackwell_arch: bool,
    has_od_binary: bool,
) -> CascadePolicy {
    if stage_tag != "compute" || hash_hex != SHADOW_CASCADES_DIGEST {
        return CascadePolicy::UseO3;
    }
    if let Some(raw) = override_opt {
        let tok = raw.trim();
        if tok.eq_ignore_ascii_case("1")
            || tok.eq_ignore_ascii_case("o3")
            || tok.eq_ignore_ascii_case("on")
        {
            return CascadePolicy::UseO3;
        }
        if tok.eq_ignore_ascii_case("od") {
            return if has_od_binary {
                CascadePolicy::UseOd
            } else {
                CascadePolicy::UseO3
            };
        }
        if tok.eq_ignore_ascii_case("0")
            || tok.eq_ignore_ascii_case("off")
            || tok.eq_ignore_ascii_case("skip")
        {
            return CascadePolicy::Skip;
        }
    }
    let affected_driver = nv_driver.is_some_and(|v| (61600..62100).contains(&v));
    if blackwell_arch && affected_driver {
        return if has_od_binary {
            CascadePolicy::UseOd
        } else {
            CascadePolicy::Skip
        };
    }
    CascadePolicy::UseO3
}

/// Selects the descriptor-heap-matched binary for `probed_limit`, failing closed on mismatch.
fn pick_heap_variant(
    pair: &DualHeapBinaries,
    probed_limit: u32,
) -> Result<(&VerifiedDxil, &'static str), String> {
    if probed_limit == 0 || probed_limit == NULL_SLOT_1M {
        return Ok((&pair.heap_1m, "1000000"));
    }
    if probed_limit == NULL_SLOT_2M {
        return match pair.heap_2m.as_ref() {
            Some(bin) => Ok((bin, "2097152")),
            None => Err(format!(
                "host requires 2,097,152-view heap (limit {probed_limit}), but heap-2097152 sidecar for {} is absent",
                pair.heap_1m.source_path.display()
            )),
        };
    }
    Err(format!(
        "unsupported host view heap limit {probed_limit} (replacements support 1,000,000 or 2,097,152 views)"
    ))
}

fn binding_allowed(shader: &HostShader, binding: &ReflectedBinding, reg: u32) -> bool {
    let in_root_list = |slots: &[u8]| {
        binding.space == ROOT_CBV_SPACE && u8::try_from(reg).is_ok_and(|s| slots.contains(&s))
    };
    match binding.kind {
        1 => binding.space == SAMPLER_SPACE && (reg as usize) < shader.static_samplers.len(),
        2 => {
            (binding.space == USER_DATA_SPACE && reg == 0 && shader.user_data_dwords() > 0)
                || in_root_list(&shader.root_cbvs)
        }
        4 => {
            in_root_list(&shader.root_srvs)
                && u8::try_from(reg).is_ok_and(rt_sites::is_rtas_slot) == binding.rtas
        }
        7 => in_root_list(&shader.root_uavs),
        _ => false,
    }
}

fn describe_shader_interface(shader: &HostShader) -> String {
    let join_u8 = |items: &[u8]| {
        items
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let ud_desc: Vec<String> = shader
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect();
    let (rtas, srvs): (Vec<u8>, Vec<u8>) = shader
        .root_srvs
        .iter()
        .copied()
        .partition(|&slot| rt_sites::is_rtas_slot(slot));
    format!(
        "user_data=b0:space0({} dwords)[{}] cbv=[{}] srv=[{}] rtas=[{}] uav=[{}] samplers=s0..s{}",
        shader.user_data_dwords(),
        ud_desc.join(" "),
        join_u8(&shader.root_cbvs),
        join_u8(&srvs),
        join_u8(&rtas),
        join_u8(&shader.root_uavs),
        shader.static_samplers.len() as i64 - 1,
    )
}

fn describe_rtas_decls(decls: &[RtasBindingSpec]) -> String {
    if decls.is_empty() {
        return String::from("none");
    }
    let items: Vec<String> = decls
        .iter()
        .map(|d| {
            let pos = if d.wants_positions {
                format!(
                    "+positions(u{},u{})",
                    crate::rt::SLOT_INSTANCES + d.slot_idx,
                    crate::rt::SLOT_POOL
                )
            } else {
                String::new()
            };
            format!(
                "t{}={}/{}{pos}",
                rt_sites::SLOT_RTAS + d.slot_idx,
                d.root_param,
                d.dword_off
            )
        })
        .collect();
    items.join(" ")
}

fn uses_position_pool(bin: &VerifiedDxil) -> bool {
    let pool_slot = u32::from(crate::rt::SLOT_POOL);
    bin.reflected.iter().any(|b| {
        b.kind == 7
            && b.space == ROOT_CBV_SPACE
            && b.first_reg <= pool_slot
            && pool_slot <= b.last_reg
    })
}

fn hash_fnv1_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |acc, &b| {
        acc.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b)
    })
}

fn merge_rtas_views(base: &HostShader, decls: &[RtasBindingSpec]) -> Result<HostShader, String> {
    let mut next = base.clone();
    for decl in decls {
        let root_tag = RootType::Other(rt_sites::USER_RTAS + u32::from(decl.slot_idx));
        if let Some(found) = base.user_data.iter().find(|u| u.root == root_tag) {
            if (found.slot, found.dword) != (decl.root_param, decl.dword_off) {
                return Err(format!(
                    "RTAS view {} mismatch: .views specifies param {}/dword {}, translation uses param {}/dword {}",
                    decl.slot_idx, decl.root_param, decl.dword_off, found.slot, found.dword
                ));
            }
        } else {
            let mut next_idx = 0u32;
            for entry in &next.user_data {
                next_idx = next_idx.max(entry.index + 1);
            }
            next.user_data.push(UserData {
                index: next_idx,
                slot: decl.root_param,
                root: root_tag,
                dword: decl.dword_off,
            });
        }

        let rtas_srv = rt_sites::SLOT_RTAS + decl.slot_idx;
        if !next.root_srvs.contains(&rtas_srv) {
            next.root_srvs.push(rtas_srv);
        }
        if decl.wants_positions {
            for uav in [
                crate::rt::SLOT_INSTANCES + decl.slot_idx,
                crate::rt::SLOT_POOL,
                rt_sites::SLOT_RT_COUNTS,
            ] {
                if !next.root_uavs.contains(&uav) {
                    next.root_uavs.push(uav);
                }
            }
        }
    }
    Ok(next)
}

fn verify_and_install(
    shader: &mut HostShader,
    binary: &VerifiedDxil,
    rtas_decls: &[RtasBindingSpec],
) -> Result<(), String> {
    let mut merged = merge_rtas_views(shader, rtas_decls)?;
    // Host-owned descriptor metadata tables (`SLOT_STRIDES` / `SLOT_SHIFTS` in
    // `ROOT_CBV_SPACE`) are always bindable globally by `draw/bind.rs` even when
    // the translated shader did not need `SLOT_STRIDES` directly.
    for b in &binary.reflected {
        if b.kind == 4
            && b.space == ROOT_CBV_SPACE
            && !b.rtas
            && b.first_reg == b.last_reg
            && let Ok(slot) = u8::try_from(b.first_reg)
            && (slot == SLOT_STRIDES || slot == SLOT_SHIFTS)
            && !merged.root_srvs.contains(&slot)
        {
            merged.root_srvs.push(slot);
        }
    }
    for b in &binary.reflected {
        let bad_span = b.last_reg < b.first_reg || (b.last_reg - b.first_reg) >= 256;
        if bad_span || (b.first_reg..=b.last_reg).any(|r| !binding_allowed(&merged, b, r)) {
            return Err(format!(
                "undeclared binding {b} (declared: {})",
                describe_shader_interface(&merged)
            ));
        }
    }

    *shader = merged;
    shader.dxil = binary.container_bytes.clone();
    shader.half_views.clear();
    shader.half_accesses = 0;
    shader.lds_meetings = [0, 0];
    shader.promoted.clear();

    let table_entries: BTreeSet<(u8, u32)> = shader
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Table)
        .map(|u| (u.slot, pegasus_shader::emit::EVERY_ENTRY))
        .collect();
    shader.slot_views = table_entries.into_iter().collect();
    Ok(())
}

/// Applies the `full-rt/` dual-heap variant for `(hash_hex, stage_tag)` on demand
/// without mutating global replacement counters or boot-time `fullrt` state.
pub(crate) fn apply_full_rt_variant(
    hash_hex: &str,
    stage_tag: &str,
    shader: &mut HostShader,
) -> Option<&'static Path> {
    let catalog = OVERRIDE_CATALOG.get()?.as_ref().ok()?;
    let canonical = STAGE_TABLE
        .iter()
        .find(|s| s.token == stage_tag)
        .map(|s| s.token)?;
    let key = ShaderKeyHash::parse(hash_hex)?;
    let entry = catalog.get(&(key, canonical))?;
    let pair = entry.full_rt.as_ref()?;

    let limit = pegasus_shader::emit::view_heap_limit();
    let (binary, heap_tag) = match pick_heap_variant(pair, limit) {
        Ok(res) => res,
        Err(reason) => {
            tracing::warn!(
                hash = hash_hex,
                stage = stage_tag,
                file_path = %pair.heap_1m.source_path.display(),
                probed_limit = limit,
                reason = %reason,
                "omnissiah rt plugin: refused full-rt variant for host heap layout; keeping stock"
            );
            return None;
        }
    };

    if let Err(reason) = verify_and_install(shader, binary, &entry.rtas_decls) {
        tracing::warn!(
            hash = hash_hex,
            stage = stage_tag,
            file_path = %binary.source_path.display(),
            reason = %reason,
            "omnissiah rt plugin: refused full-rt variant; keeping stock"
        );
        return None;
    }

    tracing::info!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %binary.source_path.display(),
        heap_variant = heap_tag,
        bytes = binary.container_bytes.len(),
        "omnissiah rt plugin: bound live full-rt dual-heap variant"
    );
    Some(binary.source_path.as_path())
}

/// Pure read-only check whether a replacement entry exists for `(hash_hex, stage_tag)`.
pub(crate) fn has_candidate(hash_hex: &str, stage_tag: &str) -> bool {
    find_override(hash_hex, stage_tag).is_some()
}

/// Replaces `shader.dxil` with the validated override for `(hash_hex, stage_tag)` and
/// merges any `.views` RTAS bindings into `shader`.
pub fn apply(hash_hex: &str, stage_tag: &str, shader: &mut HostShader) -> Option<&'static Path> {
    let entry = find_override(hash_hex, stage_tag)?;

    let mode_pair = if crate::fullrt::replacements()
        && let Some(pair) = entry.full_rt.as_ref()
    {
        crate::fullrt::twinned();
        pair
    } else if rt_counts_on()
        && let Some(pair) = entry.rt_counts.as_ref()
    {
        pair
    } else if crate::agility12::var_lds_cs_on()
        && let Some(pair) = entry.var_lds.as_ref()
    {
        pair
    } else {
        &entry.primary
    };

    let selected_pair = if stage_tag == "compute" && hash_hex == SHADOW_CASCADES_DIGEST {
        let env_val = pegasus_core::env::var("PEGASUS_NVIDIA_SHADOW_REPLACE").ok();
        let host_ctx = crate::host::host();
        let nv_drv = host_ctx.and_then(|h| h.nv_driver());
        let blackwell = host_ctx.is_some_and(|h| h.on_blackwell());
        let od_ref = entry.nvidia_od.as_ref();
        match decide_shadow_cascade_policy(
            hash_hex,
            stage_tag,
            env_val.as_deref(),
            nv_drv,
            blackwell,
            od_ref.is_some(),
        ) {
            CascadePolicy::Skip => {
                if let Some(ver) = nv_drv {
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
            CascadePolicy::UseOd => {
                let drv_text = match nv_drv {
                    Some(v) => format!("{}.{:02}", v / 100, v % 100),
                    None => String::from("override"),
                };
                tracing::info!(
                    hash = hash_hex,
                    driver = %drv_text,
                    "selecting nvidia-od replacement for 191ecaed66eea3b1 to prevent Blackwell ptxas OOM"
                );
                od_ref?
            }
            CascadePolicy::UseO3 => {
                let wanted_od = env_val
                    .as_deref()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("od"));
                if wanted_od && od_ref.is_none() {
                    tracing::warn!(
                        hash = hash_hex,
                        stage = stage_tag,
                        "PEGASUS_NVIDIA_SHADOW_REPLACE=od requested without nvidia-od sidecar; using default build"
                    );
                }
                mode_pair
            }
        }
    } else {
        mode_pair
    };

    let limit = pegasus_shader::emit::view_heap_limit();
    let (binary, heap_tag) = match pick_heap_variant(selected_pair, limit) {
        Ok(res) => res,
        Err(reason) => {
            COUNT_REFUSED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                hash = hash_hex,
                stage = stage_tag,
                file_path = %selected_pair.heap_1m.source_path.display(),
                probed_limit = limit,
                reason = %reason,
                "refused shader replacement for host heap layout; using translation"
            );
            return None;
        }
    };

    if let Err(reason) = verify_and_install(shader, binary, &entry.rtas_decls) {
        COUNT_REFUSED.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            hash = hash_hex,
            stage = stage_tag,
            file_path = %binary.source_path.display(),
            reason = %reason,
            "refused shader replacement; using translation"
        );
        return None;
    }

    COUNT_REPLACED.fetch_add(1, Ordering::Relaxed);
    if entry.heap_rtas {
        let key = ShaderKeyHash::parse(hash_hex).expect("valid hash");
        let mut users = HEAP_RTAS_USERS.lock().unwrap_or_else(|e| e.into_inner());
        if !users.contains(&key) {
            users.push(key);
        }
    }

    let b3 = blake3::hash(&binary.container_bytes).to_hex();
    tracing::info!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %binary.source_path.display(),
        heap_variant = heap_tag,
        bytes = binary.container_bytes.len(),
        blake3 = %&b3[..16],
        fnv1 = format_args!("{:016x}", hash_fnv1_64(&binary.container_bytes)),
        digest_patched = binary.digest_repaired,
        rtas_views = %describe_rtas_decls(&entry.rtas_decls),
        heap_rtas = entry.heap_rtas,
        reads_positions = uses_position_pool(binary),
        iface = %describe_shader_interface(shader),
        "applied shader replacement"
    );
    Some(binary.source_path.as_path())
}

/// Records an untranslated shader that has a replacement binary without a `.interface` sidecar.
pub fn untranslated(hash_hex: &str, stage_tag: &str) {
    let Some(entry) = find_override(hash_hex, stage_tag) else {
        return;
    };
    if entry.standalone.is_some() {
        return;
    }
    COUNT_UNTRANSLATED.fetch_add(1, Ordering::Relaxed);
    tracing::warn!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %entry.primary.heap_1m.source_path.display(),
        "replacement unused because base shader failed translation and has no .interface sidecar"
    );
}

/// Constructs a standalone `HostShader` interface from `console_prog` and a `.interface` sidecar.
pub fn without_translation(
    hash_hex: &str,
    stage_tag: &str,
    console_prog: &NativeProgram,
) -> Option<HostShader> {
    let entry = find_override(hash_hex, stage_tag)?;
    let spec = entry.standalone.as_ref()?;
    let reject = |reason: String| -> Option<HostShader> {
        COUNT_REFUSED.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            hash = hash_hex,
            stage = stage_tag,
            file_path = %entry.primary.heap_1m.source_path.display(),
            reason = %reason,
            "refused standalone .interface replacement"
        );
        None
    };

    if pegasus_shader::spill::is_spilled(console_prog) {
        return reject(String::from(
            "untranslatable program has a spilled user-data table",
        ));
    }

    let mut user_data = Vec::new();
    let mut root_cbvs = Vec::new();
    let mut root_srvs = Vec::new();
    let mut root_uavs = Vec::new();

    for param in &console_prog.layout {
        match param.root {
            RootType::Table | RootType::Constants => {
                for dword in 0..param.sgprs.max(1) {
                    let ud_idx = u32::from(param.user_data) + dword;
                    if !user_data.iter().any(|u: &UserData| u.index == ud_idx) {
                        user_data.push(UserData {
                            index: ud_idx,
                            slot: param.slot,
                            root: param.root,
                            dword,
                        });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> = console_prog
                    .used
                    .iter()
                    .filter(|u| u.slot == param.slot && u.root == param.root)
                    .map(|u| u.kind)
                    .collect();
                let list = match kinds.first().copied() {
                    Some(ResourceType::Cbv) => &mut root_cbvs,
                    Some(ResourceType::Srv) => &mut root_srvs,
                    Some(ResourceType::Uav) => &mut root_uavs,
                    _ => {
                        return reject(format!(
                            "root descriptor param {} has unsupported resource kinds {kinds:?}",
                            param.slot
                        ));
                    }
                };
                if !list.contains(&param.slot) {
                    list.push(param.slot);
                }
            }
            RootType::ResourceHeap | RootType::SamplerHeap | RootType::ImmediateSampler => {}
            RootType::Other(code) => {
                return reject(format!("unsupported layout root parameter kind {code}"));
            }
        }
    }

    let reads_table_views = console_prog
        .used
        .iter()
        .any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if reads_table_views {
        root_srvs.push(SLOT_TABLES);
    }
    if spec.needs_strides {
        root_srvs.push(SLOT_STRIDES);
    }
    if reads_table_views || spec.needs_strides {
        root_srvs.push(SLOT_SHIFTS);
    }

    if let Some(ud_idx) = spec.group_base_slot {
        if user_data.iter().any(|u| u.index == ud_idx) {
            return reject(format!(
                "group-base user-data index {ud_idx} collides with console layout"
            ));
        }
        user_data.push(UserData {
            index: ud_idx,
            slot: 0,
            root: RootType::Other(USER_GROUP_BASE),
            dword: 0,
        });
    }

    let mut samplers = Vec::with_capacity(spec.static_samplers.len());
    let mut static_samplers = Vec::with_capacity(spec.static_samplers.len());
    for &(words, is_cmp) in &spec.static_samplers {
        let mut samp = StaticSampler::from_words(words);
        if is_cmp {
            samp.filter |= 0x80;
        }
        samplers.push(words);
        static_samplers.push(samp);
    }
    user_data.sort_by_key(|u| u.index);

    let built = HostShader {
        stage: console_prog.stage,
        dxil: Vec::new(),
        writes_resource_heap: false,
        uses_heap_rtas: entry.heap_rtas,
        promoted: Vec::new(),
        slot_views: Vec::new(),
        constant_reads: Vec::new(),
        lds_meetings: [0, 0],
        half_accesses: 0,
        half_views: Vec::new(),
        root_indexed_views: Vec::new(),
        root_uavs,
        root_srvs,
        root_cbvs,
        static_samplers,
        samplers,
        user_data,
    };

    COUNT_STANDALONE.fetch_add(1, Ordering::Relaxed);
    tracing::debug!(
        hash = hash_hex,
        stage = stage_tag,
        file_path = %entry.primary.heap_1m.source_path.display(),
        iface = %describe_shader_interface(&built),
        "built standalone HostShader interface from .interface sidecar"
    );
    Some(built)
}

/// Returns `true` when the active replacement for `hash_hex` reads RTAS from the view heap.
pub fn heap_structures(hash_hex: &str) -> bool {
    let Some(key) = ShaderKeyHash::parse(hash_hex) else {
        return false;
    };
    HEAP_RTAS_USERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

/// Returns `[replaced, refused, untranslated]` cumulative counts.
#[inline]
pub fn override_counts() -> [u64; 3] {
    [
        COUNT_REPLACED.load(Ordering::Relaxed),
        COUNT_REFUSED.load(Ordering::Relaxed),
        COUNT_UNTRANSLATED.load(Ordering::Relaxed),
    ]
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn log_report() {
    let [replaced, refused, untrans] = override_counts();
    let standalone = COUNT_STANDALONE.load(Ordering::Relaxed);
    tracing::debug!(
        replaced_count = replaced,
        standalone_count = standalone,
        refused_count = refused,
        untranslated_count = untrans,
        "shader_replace totals"
    );
}

#[cfg(test)]
mod shader_replace_unit_tests {
    use super::*;

    struct TempScratchDir(PathBuf);

    impl TempScratchDir {
        fn create(tag: &str) -> Self {
            let pid = std::process::id();
            let folder = std::env::temp_dir().join(format!("pegasus_replace_{tag}_{pid}"));
            let _ = std::fs::remove_dir_all(&folder);
            std::fs::create_dir_all(&folder).expect("create temp scratch dir");
            Self(folder)
        }
    }

    impl Drop for TempScratchDir {
        fn drop(&mut self) {
            let target = &self.0;
            let _ = std::fs::remove_dir_all(target);
        }
    }

    fn fake_bin(name: &str) -> VerifiedDxil {
        VerifiedDxil {
            source_path: PathBuf::from(name),
            container_bytes: Vec::new(),
            digest_repaired: false,
            reflected: Vec::new(),
        }
    }

    fn fake_pair(p1m: &str, p2m: Option<&str>) -> DualHeapBinaries {
        DualHeapBinaries {
            heap_1m: fake_bin(p1m),
            heap_2m: p2m.map(fake_bin),
        }
    }

    #[test]
    fn program_digest_validates_lowercase_16_hex_digits() {
        assert_eq!(
            std::mem::size_of::<ShaderKeyHash>(),
            std::mem::size_of::<u64>()
        );
        let parsed = ShaderKeyHash::parse(SHADOW_CASCADES_DIGEST).expect("valid hex");
        assert_eq!(parsed.0, 0x191ecaed66eea3b1);

        for invalid in [
            "191ECAED66EEA3B1",
            "191ecaed66eea3",
            "191ecaed66eea3bz",
            "191ecaed66eea3bZ",
        ] {
            assert!(ShaderKeyHash::parse(invalid).is_none());
        }

        let (key, stage_str, kind) =
            split_override_filename("191ecaed66eea3b1.compute.dxil", ".dxil")
                .expect("valid filename");
        assert_eq!(key, parsed);
        assert_eq!(stage_str, "compute");
        assert_eq!(kind, ShaderKind::Compute);
        assert!(split_override_filename("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
    }

    #[test]
    fn shadow_cascade_policy_targets_blackwell_driver_window_and_env_overrides() {
        let h = SHADOW_CASCADES_DIGEST;
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", None, Some(61742), false, true),
            CascadePolicy::UseO3
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", None, Some(61692), false, false),
            CascadePolicy::UseO3
        );

        for drv in [61656u32, 61664, 61692, 61714] {
            assert_eq!(
                decide_shadow_cascade_policy(h, "compute", None, Some(drv), true, true),
                CascadePolicy::UseOd
            );
            assert_eq!(
                decide_shadow_cascade_policy(h, "compute", None, Some(drv), true, false),
                CascadePolicy::Skip
            );
        }

        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", None, Some(62147), true, true),
            CascadePolicy::UseO3
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", None, None, true, true),
            CascadePolicy::UseO3
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", Some("1"), Some(61664), true, true),
            CascadePolicy::UseO3
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", Some("o3"), Some(61664), true, true),
            CascadePolicy::UseO3
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", Some("od"), Some(61742), false, true),
            CascadePolicy::UseOd
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", Some("od"), Some(61742), false, false),
            CascadePolicy::UseO3
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", Some("0"), Some(61742), false, true),
            CascadePolicy::Skip
        );
        assert_eq!(
            decide_shadow_cascade_policy(h, "compute", Some("off"), Some(62147), true, true),
            CascadePolicy::Skip
        );
        assert_eq!(
            decide_shadow_cascade_policy(
                "07c93bfb77fecebb",
                "compute",
                Some("0"),
                Some(61664),
                true,
                true
            ),
            CascadePolicy::UseO3
        );
    }

    #[test]
    fn dual_heap_selector_matches_1m_and_2m_and_fails_closed() {
        let pairs = [
            fake_pair("base.dxil", Some("heap-2097152/base.dxil")),
            fake_pair("full-rt/base.dxil", Some("full-rt/heap-2097152/base.dxil")),
            fake_pair("counts/base.dxil", Some("counts/heap-2097152/base.dxil")),
            fake_pair(
                "nvidia-od/base.dxil",
                Some("nvidia-od/heap-2097152/base.dxil"),
            ),
        ];

        for pair in &pairs {
            let (b0, tag0) = pick_heap_variant(pair, 0).expect("unprobed defaults to 1M");
            assert_eq!(b0.source_path, pair.heap_1m.source_path);
            assert_eq!(tag0, "1000000");

            let (b1, tag1) = pick_heap_variant(pair, NULL_SLOT_1M).expect("1M match");
            assert_eq!(b1.source_path, pair.heap_1m.source_path);
            assert_eq!(tag1, "1000000");

            let (b2, tag2) = pick_heap_variant(pair, NULL_SLOT_2M).expect("2M match");
            assert_eq!(b2.source_path, pair.heap_2m.as_ref().unwrap().source_path);
            assert_eq!(tag2, "2097152");
        }

        let only_1m = fake_pair("missing2m.dxil", None);
        assert!(pick_heap_variant(&only_1m, NULL_SLOT_1M).is_ok());
        let err_2m = pick_heap_variant(&only_1m, NULL_SLOT_2M)
            .err()
            .expect("2M without sidecar must fail closed");
        assert!(
            err_2m.contains("heap-2097152"),
            "unexpected error: {err_2m}"
        );

        let err_unknown = pick_heap_variant(&pairs[0], 1_500_000)
            .err()
            .expect("unsupported heap limit must fail closed");
        assert!(
            err_unknown.contains("1500000"),
            "unexpected error: {err_unknown}"
        );
    }

    #[test]
    fn directory_fingerprint_sensitive_to_all_heap_2m_subdirs() {
        let scratch = TempScratchDir::create("fp_test");
        let mut prev_fp = hash_replacement_tree(&scratch.0);

        for subdir in [
            "heap-2097152",
            "nvidia-od/heap-2097152",
            "full-rt/heap-2097152",
            "counts/heap-2097152",
        ] {
            let sub = scratch.0.join(subdir);
            std::fs::create_dir_all(&sub).unwrap();
            std::fs::write(sub.join("0000000000000001.compute.dxil"), subdir.as_bytes()).unwrap();
            let cur_fp = hash_replacement_tree(&scratch.0);
            assert_ne!(cur_fp, prev_fp, "fingerprint missed change in {subdir}");
            prev_fp = cur_fp;
        }
    }

    #[test]
    fn view_heap_layout_constants_align_with_host_descriptor_limits() {
        let specs = [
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
        for (views, null_slot, title_limit, heap_view) in specs {
            let computed_null = views - 1;
            let computed_end = computed_null - 1 - (1 << 17) - (1 << 18);
            assert_eq!(computed_null, null_slot);
            assert_eq!(computed_end, title_limit);
            assert_eq!(computed_end, crate::descriptor::host::title_end(views));
            assert_eq!(computed_end + 1, heap_view);
        }
    }

    #[test]
    fn no_hlsl_source_hardcodes_1m_heap_slot_literals() {
        let hlsl_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let mut checked = 0usize;
        let banned = ["999999u", "606783u", "606782u"];

        for entry in std::fs::read_dir(&hlsl_dir).expect("shaders/replace readable") {
            let path = entry.expect("dir entry").path();
            if !matches!(
                path.extension().and_then(ffi::OsStr::to_str),
                Some("hlsl" | "hlsli")
            ) {
                continue;
            }
            if basename_utf8(&path) == "view_heap_layout.hlsli" {
                continue;
            }
            checked += 1;
            let src = std::fs::read_to_string(&path).expect("read HLSL");
            let mut in_comment = false;

            for (idx, line) in src.lines().enumerate() {
                let code = strip_comments(line, &mut in_comment);
                for lit in banned {
                    check_literal_absent(&path, idx + 1, &code, lit);
                }
                let _ = idx;
            }
        }
        assert!(
            checked >= 15,
            "expected >= 15 HLSL files, checked {checked}"
        );
    }

    fn check_literal_absent(path: &Path, line_no: usize, code: &str, literal: &str) {
        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
        for (pos, _) in code.match_indices(literal) {
            let left = pos
                .checked_sub(1)
                .and_then(|k| code.as_bytes().get(k).copied());
            let right = code.as_bytes().get(pos + literal.len()).copied();
            let ok = left.is_some_and(is_ident) || right.is_some_and(is_ident);
            let msg = format!(
                "{}:{line_no}: hardcoded {literal} found outside view_heap_layout.hlsli",
                path.display()
            );
            assert!(ok, "{msg}");
        }
    }

    #[test]
    fn rt_counts_uav_references_remain_guarded_by_ifdef() {
        let hlsl_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let mut checked = 0usize;
        let mut guarded_hits = 0usize;

        for entry in std::fs::read_dir(&hlsl_dir).expect("shaders/replace readable") {
            let path = entry.expect("dir entry").path();
            if !matches!(
                path.extension().and_then(ffi::OsStr::to_str),
                Some("hlsl" | "hlsli")
            ) {
                continue;
            }
            checked += 1;
            let src = std::fs::read_to_string(&path).expect("read HLSL");
            let mut depth = 0usize;
            let mut rt_stack = Vec::new();

            for (idx, line) in src.lines().enumerate() {
                let trimmed = line.trim_start();
                if trimmed.starts_with("#if") {
                    depth += 1;
                    if trimmed.split_whitespace().eq(["#ifdef", "RT_COUNTS"]) {
                        rt_stack.push(depth);
                    }
                } else if trimmed.starts_with("#endif") {
                    if rt_stack.last() == Some(&depth) {
                        rt_stack.pop();
                    }
                    depth = depth.saturating_sub(1);
                }
                if !trimmed.starts_with("//")
                    && (trimmed.contains("register(u252, space1)")
                        || trimmed.contains("rt_counts."))
                {
                    assert!(
                        !rt_stack.is_empty(),
                        "{}:{}: RT counter access outside #ifdef RT_COUNTS",
                        path.display(),
                        idx + 1
                    );
                    guarded_hits += 1;
                }
                let _ = idx;
            }
        }
        assert!(
            checked >= 15,
            "expected >= 15 HLSL files, checked {checked}"
        );
        assert_eq!(guarded_hits, 0);
    }

    fn strip_comments(line: &str, block: &mut bool) -> String {
        let bytes = line.as_bytes();
        let mut res = String::with_capacity(line.len());
        let mut pos = 0usize;
        while pos < bytes.len() {
            if *block {
                if pos + 1 < bytes.len() && bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    *block = false;
                    pos += 2;
                } else {
                    pos += 1;
                }
                continue;
            }
            if pos + 1 < bytes.len() && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
                break;
            }
            if pos + 1 < bytes.len() && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                *block = true;
                pos += 2;
                continue;
            }
            res.push(bytes[pos] as char);
            pos += 1;
        }
        res
    }

    fn synthetic_dxil(kind_raw: u16) -> Vec<u8> {
        let mut dxil = Vec::with_capacity(28);
        dxil.extend_from_slice(&((u32::from(kind_raw) << 16) | 0x0066).to_le_bytes());
        dxil.extend_from_slice(&7u32.to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0106u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&4u32.to_le_bytes());
        dxil.extend_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);

        let psv0 = [0u8; 8];
        let off0 = 0x20u32 + 8;
        let off1 = off0 + 8 + dxil.len() as u32;
        let total = off1 + 8 + psv0.len() as u32;

        let mut buf = Vec::with_capacity(total as usize);
        buf.extend_from_slice(b"DXBC");
        buf.extend_from_slice(&[0u8; 16]);
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&total.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&off0.to_le_bytes());
        buf.extend_from_slice(&off1.to_le_bytes());
        buf.extend_from_slice(b"DXIL");
        buf.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        buf.extend_from_slice(&dxil);
        buf.extend_from_slice(b"PSV0");
        buf.extend_from_slice(&(psv0.len() as u32).to_le_bytes());
        buf.extend_from_slice(&psv0);

        let digest = pegasus_shader::emit::container_digest(&buf);
        buf[4..20].copy_from_slice(&digest);
        buf
    }

    fn mirror_dir(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).expect("mkdir");
        for ent in std::fs::read_dir(src).expect("readdir") {
            let ent = ent.expect("dir entry");
            let from = ent.path();
            let to = dst.join(ent.file_name());
            if from.is_dir() {
                mirror_dir(&from, &to);
            } else if from.is_file() {
                std::fs::copy(&from, &to).expect("copy file");
            }
        }
        let _ = src;
    }

    #[test]
    fn in_place_v280_upgrade_ignores_retired_files_preserves_custom_mod_and_loads_v300_bundles() {
        let scratch = TempScratchDir::create("v280_upgrade_test");
        let root = &scratch.0;
        let heap_2m = root.join("heap-2097152");
        std::fs::create_dir_all(&heap_2m).unwrap();

        let cs_dxil = synthetic_dxil(5);
        let ps_dxil = synthetic_dxil(0);

        let built_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/shader-replace");
        if built_dir.join("002e93a6cc2aa355.compute.dxil").is_file() {
            mirror_dir(&built_dir, root);
        } else {
            const V300_BUNDLES: [(&str, &str, bool); 21] = [
                ("002e93a6cc2aa355", "compute", true),
                ("02384a60fda6f2d0", "compute", false),
                ("07c93bfb77fecebb", "compute", true),
                ("0e64f14fae060d04", "compute", true),
                ("1f1fbd86759b3da2", "compute", false),
                ("240cb516c1af0bc3", "compute", false),
                ("2620618869072a85", "compute", false),
                ("31d703207b51549a", "compute", false),
                ("34fb51b8a0312e82", "compute", false),
                ("4e9b58cc637d9272", "compute", false),
                ("65de113e23fa4fdd", "compute", false),
                ("67353810417f6c19", "compute", false),
                ("7c649c422f6208e4", "pixel", false),
                ("96ccb14ef981fd85", "compute", true),
                ("a1bf269d5b19f025", "compute", false),
                ("b1eb5db361c10621", "compute", false),
                ("b8f3f7979d6bbc50", "compute", false),
                ("c07823591d4c66c0", "compute", false),
                ("dbdbf36298727135", "compute", true),
                ("e4a9f58e3acfcf7b", "compute", false),
                ("eae3498e6553afa8", "compute", false),
            ];
            for (hex, stg, sidecars) in V300_BUNDLES {
                let bytes = if stg == "pixel" { &ps_dxil } else { &cs_dxil };
                std::fs::write(root.join(format!("{hex}.{stg}.dxil")), bytes).unwrap();
                std::fs::write(heap_2m.join(format!("{hex}.{stg}.dxil")), bytes).unwrap();
                if sidecars {
                    std::fs::write(root.join(format!("{hex}.{stg}.views")), "0 1 0\n").unwrap();
                }
            }
        }

        let baseline_fp = hash_replacement_tree(root);

        let retired_files: [(&str, &[u8]); 14] = [
            ("02737aba304c298a.compute.dxil", &cs_dxil),
            ("02737aba304c298a.compute_2m.dxil", &cs_dxil),
            ("02737aba304c298a.compute.views", b"0 1 0\n"),
            ("02737aba304c298a.compute.interface", b"strides\n"),
            ("02737aba304c298a.compute.hlsl", b"// retired\n"),
            ("191ecaed66eea3b1.compute.dxil", &cs_dxil),
            ("4031c6c05fa7ec48.compute.dxil", &cs_dxil),
            ("71883e40620a567a.compute.dxil", &cs_dxil),
            ("81c535cf85fd9fd5.compute.dxil", &cs_dxil),
            ("c3f65a5eb6b8cbb3.pixel.dxil", &ps_dxil),
            ("trace_shadow_rays.hlsli", b"// retired\n"),
            ("rt_tile_classes.hlsli", b"// retired\n"),
            ("classification_list_counts.hlsli", b"// retired\n"),
            ("sr_temporal_resolve_common.hlsli", b"// retired\n"),
        ];
        for (name, data) in retired_files {
            std::fs::write(root.join(name), data).unwrap();
        }
        std::fs::write(heap_2m.join("02737aba304c298a.compute.dxil"), &cs_dxil).unwrap();
        std::fs::create_dir_all(root.join("nvidia-od/heap-2097152")).unwrap();
        std::fs::write(
            root.join("nvidia-od/191ecaed66eea3b1.compute.dxil"),
            &cs_dxil,
        )
        .unwrap();
        std::fs::write(
            root.join("nvidia-od/heap-2097152/191ecaed66eea3b1.compute.dxil"),
            &cs_dxil,
        )
        .unwrap();

        assert_eq!(hash_replacement_tree(root), baseline_fp);

        let clean = scan_catalog_dir(root).unwrap();
        assert_eq!(clean.entries.len(), 21);
        assert_eq!(clean.refused, 0);
        assert_eq!(clean.retired_ignored, retired_files.len() as u64);
        assert_eq!(
            clean
                .entries
                .values()
                .filter(|e| e.primary.heap_2m.is_some())
                .count(),
            21
        );
        assert_eq!(
            clean
                .entries
                .values()
                .filter(|e| !e.rtas_decls.is_empty())
                .count(),
            5
        );
        assert_eq!(
            clean
                .entries
                .values()
                .filter(|e| e.standalone.is_some())
                .count(),
            0
        );
        for retired_key in [
            (ShaderKeyHash(0x0273_7aba_304c_298a), "compute"),
            (ShaderKeyHash(0x191e_caed_66ee_a3b1), "compute"),
            (ShaderKeyHash(0x4031_c6c0_5fa7_ec48), "compute"),
            (ShaderKeyHash(0x7188_3e40_620a_567a), "compute"),
            (ShaderKeyHash(0x81c5_35cf_85fd_9fd5), "compute"),
            (ShaderKeyHash(0xc3f6_5a5e_b6b8_cbb3), "pixel"),
        ] {
            assert!(!clean.entries.contains_key(&retired_key));
        }

        std::fs::write(root.join("deadbeefcafebabe.compute.dxil"), &cs_dxil).unwrap();
        std::fs::write(heap_2m.join("deadbeefcafebabe.compute.dxil"), &cs_dxil).unwrap();
        let with_mod = scan_catalog_dir(root).unwrap();
        assert_eq!(with_mod.entries.len(), 22);
        assert_eq!(with_mod.refused, 0);
        assert_eq!(with_mod.retired_ignored, retired_files.len() as u64);
        assert!(
            with_mod
                .entries
                .contains_key(&(ShaderKeyHash(0xdead_beef_cafe_babe), "compute"))
        );
    }

    #[test]
    fn tiled_directional_shadow_replacements_keep_uint_loads_and_output_modifiers() {
        let replace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let shaders = [
            ("65de113e23fa4fdd.compute.hlsl", "e_0_320", "e_0_6e0"),
            ("31d703207b51549a.compute.hlsl", "s_0_320", "s_0_6e0"),
            ("240cb516c1af0bc3.compute.hlsl", "s_0_320", "s_0_6e0"),
        ];
        for (file, stencil_slot, rt_shadow_slot) in shaders {
            let src = std::fs::read_to_string(replace_root.join(file))
                .unwrap_or_else(|e| panic!("failed to read {file}: {e}"));
            assert!(
                src.contains("Texture2D<uint4> tex_u("),
                "{file}: must declare Texture2D<uint4> tex_u() for integer-format texture loads"
            );
            assert!(
                !src.contains(&format!("tex({stencil_slot})")),
                "{file}: X24_TYPELESS_G8_UINT stencil view ({stencil_slot}) must not be loaded via Texture2D<float4>"
            );
            assert!(
                !src.contains(&format!("tex({rt_shadow_slot})")),
                "{file}: R16_UINT denoised RT shadow view ({rt_shadow_slot}) must not be loaded via Texture2D<float4>"
            );
            assert_eq!(
                src.matches(&format!("tex_u({stencil_slot})")).count(),
                1,
                "{file}: expected 1 unsigned integer stencil load"
            );
            assert_eq!(
                src.matches(&format!("tex_u({rt_shadow_slot})")).count(),
                12,
                "{file}: expected 12 unsigned integer RT shadow loads"
            );
        }

        // Guard against dropped RDNA2 mul:2 / div:2 output modifiers in Pass 24A tiled misc variants.
        let alpha_src = std::fs::read_to_string(replace_root.join("31d703207b51549a.compute.hlsl"))
            .expect("read 31d703207b51549a.compute.hlsl");
        for (pc, expected_scale) in [
            ("// 00060c", "2.0f)"),
            ("// 000684", "2.0f)"),
            ("// 00068c", "2.0f)"),
            ("// 0006dc", "2.0f)"),
            ("// 0013f0", "0.5f)"),
            ("// 001cf8", "2.0f)"),
            ("// 00310c", "0.5f)"),
            ("// 003114", "0.5f)"),
            ("// 004bc8", "0.5f)"),
            ("// 0054d0", "2.0f)"),
            ("// 0068e4", "0.5f)"),
            ("// 0068ec", "0.5f)"),
        ] {
            let line = alpha_src
                .lines()
                .find(|l| l.trim_end().ends_with(pc))
                .unwrap_or_else(|| panic!("31d70320: missing instruction {pc}"));
            assert!(
                line.contains(expected_scale),
                "31d70320 {pc} missing output modifier {expected_scale}: {line}"
            );
        }

        let hair_src = std::fs::read_to_string(replace_root.join("240cb516c1af0bc3.compute.hlsl"))
            .expect("read 240cb516c1af0bc3.compute.hlsl");
        for (pc, expected_scale) in [
            ("// 000624", "2.0f)"),
            ("// 00069c", "2.0f)"),
            ("// 0006a4", "2.0f)"),
            ("// 0006f4", "2.0f)"),
            ("// 0013e4", "0.5f)"),
            ("// 0031d0", "0.5f)"),
            ("// 0031d8", "0.5f)"),
            ("// 004c58", "0.5f)"),
            ("// 006a38", "0.5f)"),
            ("// 006a40", "0.5f)"),
        ] {
            let line = hair_src
                .lines()
                .find(|l| l.trim_end().ends_with(pc))
                .unwrap_or_else(|| panic!("240cb516: missing instruction {pc}"));
            assert!(
                line.contains(expected_scale),
                "240cb516 {pc} missing output modifier {expected_scale}: {line}"
            );
        }
    }

    #[test]
    fn pass26b_poisson_denoise_atlas_divmod_is_exact_without_udiv() {
        // Mirrors `mulhi_u32` + `make_atlas_divisor` + `divmod_atlas` in
        // `b1eb5db361c10621.compute.hlsl` and `c07823591d4c66c0.compute.hlsl`.
        fn mulhi_u32(a: u32, b: u32) -> u32 {
            let al = a & 0xFFFF;
            let ah = a >> 16;
            let bl = b & 0xFFFF;
            let bh = b >> 16;
            let p0 = al * bl;
            let p1 = al * bh;
            let p2 = ah * bl;
            let p3 = ah * bh;
            let mid = (p0 >> 16) + (p1 & 0xFFFF) + (p2 & 0xFFFF);
            p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16)
        }

        fn divmod_atlas(n: u32, d: u32) -> (u32, u32) {
            let is_pow2 = (d & d.wrapping_sub(1)) == 0;
            let shift = d.trailing_zeros();
            let mask = d.wrapping_sub(1);
            let mut m = 1u32;
            if !is_pow2 && d < 0x8000_0000 {
                let approx = (1.0f32 / (d as f32)) * 4294967295.0f32;
                m = if approx >= 4294967295.0f32 {
                    u32::MAX
                } else {
                    approx as u32
                };
                for _ in 0..2 {
                    let hi = mulhi_u32(m, d);
                    let lo = m.wrapping_mul(d);
                    if hi != 0 {
                        m = m.wrapping_sub(mulhi_u32(lo, m).wrapping_add(1));
                    } else {
                        m = m.wrapping_add(mulhi_u32(0u32.wrapping_sub(lo), m));
                    }
                }
                if mulhi_u32(m, d) != 0 {
                    m = m.wrapping_sub(1);
                }
                if mulhi_u32(m.wrapping_add(1), d) == 0 {
                    m = m.wrapping_add(1);
                }
            }
            if is_pow2 {
                (n >> shift, n & mask)
            } else {
                let mut q = mulhi_u32(n, m);
                let mut r = n.wrapping_sub(q.wrapping_mul(d));
                if r >= d {
                    q = q.wrapping_add(1);
                    r = r.wrapping_sub(d);
                }
                (q, r)
            }
        }

        let test_divisors: Vec<u32> = (1..=1025)
            .chain([
                1536,
                2047,
                2048,
                2049,
                4095,
                4096,
                4097,
                8191,
                8192,
                65535,
                65536,
                65537,
                1_000_000,
                16_777_215,
                16_777_216,
                0x7FFF_FFFF,
                0x8000_0000,
                0x8000_0001,
                0xFFFF_FFFE,
                0xFFFF_FFFF,
            ])
            .collect();
        let edge_numerators = [
            0u32,
            1,
            2,
            3,
            255,
            256,
            511,
            512,
            1023,
            1024,
            4095,
            4096,
            65535,
            65536,
            131071,
            262143,
            1_048_575,
            0x00FF_FFFF,
            0x7FFF_FFFF,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ];
        for &d in &test_divisors {
            for &n in &edge_numerators {
                let (q, r) = divmod_atlas(n, d);
                assert_eq!((q, r), (n / d, n % d), "divmod mismatch for n={n}, d={d}");
            }
            for k in 0..=4u32 {
                if let Some(base) = d.checked_mul(k) {
                    for delta in [0u32, 1] {
                        if let Some(n) = base.checked_sub(delta) {
                            assert_eq!(divmod_atlas(n, d), (n / d, n % d));
                        }
                        if let Some(n) = base.checked_add(delta) {
                            assert_eq!(divmod_atlas(n, d), (n / d, n % d));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pass26b_poisson_denoise_algebraic_depth_compare_matches_linear_z() {
        // Verifies exact algebraic equivalence of:
        //   old: |1.0 - center_z / tap_z|,  z = |c0| / |c1 + 1 - raw|
        //   new: |1.0 - |c1 + 1 - tap_raw| * (1.0 / |c1 + 1 - center_raw|)|
        let c0_abs = 0.1f32;
        for c1_p1 in [0.0f32, 1.0f32, -0.0005f32, 1.0002f32] {
            for &center_raw in &[0.0001f32, 0.005f32, 0.05f32, 0.25f32, 0.75f32, 0.999f32] {
                if (c1_p1 - center_raw).abs() < 1e-7 {
                    continue;
                }
                let center_z = c0_abs / (c1_p1 - center_raw).abs();
                let inv_center_denom = 1.0f32 / (c1_p1 - center_raw).abs();
                for &tap_raw in &[
                    center_raw,
                    center_raw * 0.999,
                    center_raw * 1.001,
                    center_raw * 0.95,
                    center_raw * 1.05,
                    0.5f32,
                    c1_p1, // skybox infinity edge case
                ] {
                    let old_rel = {
                        let tap_z = c0_abs / (c1_p1 - tap_raw).abs();
                        (1.0f32 - center_z / tap_z).abs()
                    };
                    let new_rel = (1.0f32 - (c1_p1 - tap_raw).abs() * inv_center_denom).abs();
                    assert!(
                        (old_rel - new_rel).abs() <= 1e-5 * old_rel.max(1.0),
                        "depth mismatch c1_p1={c1_p1} center={center_raw} tap={tap_raw}: old={old_rel} new={new_rel}"
                    );
                }
            }
        }
    }

    #[test]
    fn pass26b_replacement_shader_invariants() {
        let replace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let files = [
            "b1eb5db361c10621.compute.hlsl",
            "c07823591d4c66c0.compute.hlsl",
            "7c649c422f6208e4.pixel.hlsl",
        ];
        for file in files {
            let src = std::fs::read_to_string(replace_root.join(file))
                .unwrap_or_else(|e| panic!("failed to read {file}: {e}"));
            assert!(
                src.contains("#include \"view_heap_layout.hlsli\""),
                "{file}: must include view_heap_layout.hlsli for dual 1M/2M heap safety"
            );
            assert!(
                !src.contains("[WaveSize("),
                "{file}: must remain wave-size agnostic (no [WaveSize(N)] lock)"
            );
            for forbidden in ["999999u", "606783u", "606782u"] {
                assert!(
                    !src.contains(forbidden),
                    "{file}: must not hardcode 1M heap constant {forbidden}"
                );
            }
        }

        // Detour 7 + Pass 26B invariants on Poisson shadow denoisers.
        for file in [
            "b1eb5db361c10621.compute.hlsl",
            "c07823591d4c66c0.compute.hlsl",
        ] {
            let src = std::fs::read_to_string(replace_root.join(file)).unwrap();
            assert!(
                src.contains("box_sum * (1.0f / 9.0f)"),
                "{file}: missing Detour 7 1/9 norm"
            );
            assert!(
                src.contains("min(63u,"),
                "{file}: missing 6-bit shadow clamp"
            );
            assert!(src.contains("min(3u,"), "{file}: missing 2-bit class clamp");
            assert!(
                src.contains("divmod_atlas("),
                "{file}: missing UDIV-free divmod_atlas"
            );
            assert!(
                src.contains("inv_center_denom"),
                "{file}: missing algebraic depth compare"
            );
        }

        // PS_Composite invariants: local exposure stays unconditionally enabled (no disable-local-exposure
        // compile-out footgun), adapt_exp sunk into !use_lut, depth sunk into b60 >= 1.
        let comp =
            std::fs::read_to_string(replace_root.join("7c649c422f6208e4.pixel.hlsl")).unwrap();
        assert!(!comp.contains("PEGASUS_DISABLE_LOCAL_EXPOSURE"));
        assert!(comp.contains("local_gain = exp2("));
        let pos_use_lut = comp.find("if (use_lut)").expect("if (use_lut)");
        let pos_b60 = comp
            .find("if (asint(buf_b60.Load(s_b60)) >= 1)")
            .expect("buf_b60 guard");
        let pos_depth = comp.find("const float depth_raw").expect("depth_raw");
        let pos_else = comp[pos_use_lut..].find("} else {").expect("use_lut else") + pos_use_lut;
        let pos_adapt = comp.find("float adapt_exp = exp_in;").expect("adapt_exp");
        assert!(
            pos_depth > pos_b60 && pos_depth < pos_else,
            "depth_raw must stay sunk inside buf_b60 >= 1"
        );
        assert!(
            pos_adapt > pos_else,
            "adapt_exp must stay sunk inside !use_lut else branch"
        );
    }

    #[test]
    fn verify_and_install_allows_host_owned_slot_strides_without_interface_sidecar() {
        let mut base = HostShader {
            stage: pegasus_shader::HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x42, 0x43],
            user_data: vec![
                UserData {
                    index: 4,
                    slot: 0,
                    root: RootType::Table,
                    dword: 0,
                },
                UserData {
                    index: 5,
                    slot: 1,
                    root: RootType::Table,
                    dword: 0,
                },
                UserData {
                    index: 7,
                    slot: 0,
                    root: RootType::Other(USER_GROUP_BASE),
                    dword: 0,
                },
                UserData {
                    index: 8,
                    slot: 1,
                    root: RootType::Other(rt_sites::USER_RTAS),
                    dword: 24,
                },
            ],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: vec![SLOT_TABLES, SLOT_SHIFTS, rt_sites::SLOT_RTAS],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            promoted: Vec::new(),
            writes_resource_heap: false,
            uses_heap_rtas: true,
        };
        let bin = VerifiedDxil {
            source_path: PathBuf::from("002e93a6cc2aa355.compute.dxil"),
            container_bytes: vec![1, 2, 3, 4],
            digest_repaired: false,
            reflected: vec![
                ReflectedBinding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    first_reg: 0,
                    last_reg: 0,
                    rtas: false,
                },
                ReflectedBinding {
                    kind: 4,
                    space: ROOT_CBV_SPACE,
                    first_reg: u32::from(rt_sites::SLOT_RTAS),
                    last_reg: u32::from(rt_sites::SLOT_RTAS),
                    rtas: true,
                },
                ReflectedBinding {
                    kind: 4,
                    space: ROOT_CBV_SPACE,
                    first_reg: u32::from(SLOT_TABLES),
                    last_reg: u32::from(SLOT_TABLES),
                    rtas: false,
                },
                ReflectedBinding {
                    kind: 4,
                    space: ROOT_CBV_SPACE,
                    first_reg: u32::from(SLOT_SHIFTS),
                    last_reg: u32::from(SLOT_SHIFTS),
                    rtas: false,
                },
                ReflectedBinding {
                    kind: 4,
                    space: ROOT_CBV_SPACE,
                    first_reg: u32::from(SLOT_STRIDES),
                    last_reg: u32::from(SLOT_STRIDES),
                    rtas: false,
                },
            ],
        };
        let decls = [RtasBindingSpec {
            slot_idx: 0,
            root_param: 1,
            dword_off: 24,
            wants_positions: false,
        }];
        verify_and_install(&mut base, &bin, &decls)
            .expect("replacement using host SLOT_STRIDES must install on translated interface");
        assert!(base.root_srvs.contains(&SLOT_STRIDES));
        assert!(base.uses_heap_rtas);
    }

    #[test]
    fn scan_catalog_fails_fast_when_only_uncompiled_hlsl_staged() {
        let unique = format!(
            "pegasus_shader_replace_hlsl_guard_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        // Empty dir remains valid (zero overrides, zero uncompiled HLSL).
        assert!(
            scan_catalog(&dir)
                .expect("empty shader-replace dir should succeed")
                .is_empty()
        );
        // Raw HLSL source staged instead of compiled DXIL must fail loudly instead of silently returning 0 bundles.
        std::fs::write(
            dir.join("002e93a6cc2aa355.compute.hlsl"),
            b"[numthreads(8,8,1)] void main() {}",
        )
        .expect("write hlsl");
        let err = match scan_catalog(&dir) {
            Err(e) => e,
            Ok(_) => panic!("raw .hlsl-only dir must fail fast"),
        };
        assert!(
            err.contains("uncompiled .hlsl/.hlsli"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
