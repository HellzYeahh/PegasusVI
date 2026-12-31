//! Xbox Series (`D3D12.X`) pipeline state objects and deduplicated shader
//! translation registry.
//!
//! Title graphics, compute, extended compute, and stream pipeline creations
//! intern raw console shader containers by full BLAKE3 digest, record stream
//! graphics state and warm-start recipes, and dispatch asynchronous host PSO
//! compilation through [`make`]. Each emulated COM pipeline preserves the exact
//! console object layout (`packet: [u32; 8]` at `+0x10`, zeroed because command
//! list put limits remain zeroed).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pegasus_shader::emit::HostShader;
use pegasus_shader::gfx10::{Encoding, decode as decode_rdna};
use pegasus_shader::native::StageIo;
use pegasus_shader::{Container, FourCC, HwStage, NativeProgram, UsedResource};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};

pub(crate) mod blobs;
mod created;
pub(crate) mod dxcache_trim;
pub(crate) mod host;
mod make;
mod manifest;
pub mod pgsp;
pub mod prepare;
pub(crate) mod samplers;
pub(crate) mod seh_guard;
pub(crate) mod ui_prune;

pub use created::recipes;
pub use make::{compile_host_flags, gameplay_active, keep_pso_resident};
pub use manifest::static_shader_abi_hex;

const fn pipeline_interfaces() -> [Iid; 4] {
    let pso_iid = guid(
        0x765a_30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    );
    let base = crate::resource::PAGEABLE_IIDS;
    [pso_iid, base[0], base[1], base[2]]
}

const PIPELINE_IIDS: [Iid; 4] = pipeline_interfaces();

/// ABI match for `D3D12_SHADER_BYTECODE`.
#[repr(C)]
pub(crate) struct Bytecode {
    pub(crate) code: *const u8,
    pub(crate) size: usize,
}

/// ABI match for `D3D12_PIPELINE_STATE_STREAM_DESC`.
#[repr(C)]
pub(crate) struct StreamDesc {
    byte_len: usize,
    data_ptr: *const u8,
}

/// ABI prefix of `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[repr(C)]
pub(crate) struct GraphicsHead {
    pub(crate) root: This,
    pub(crate) stages: [Bytecode; 5],
}

const LEGACY_GFX_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

/// ABI prefix of `D3D12_COMPUTE_PIPELINE_STATE_DESC`.
#[repr(C)]
pub(crate) struct ComputeHead {
    pub(crate) root: This,
    pub(crate) stage: Bytecode,
}

/// Content-deduplicated console shader container with lazy host DXIL variants.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    console_code: Vec<u8>,
    translated: OnceLock<Option<Translated>>,
    baseline: OnceLock<Option<Translated>>,
    masked: OnceLock<Option<Translated>>,
    mesh_pixel: OnceLock<Option<Translated>>,
    mesh_baseline: OnceLock<Option<Translated>>,
    mesh_masked: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Translated host shader paired with static RDNA resource and store metadata.
pub(crate) struct Translated {
    pub(crate) host: HostShader,
    pub(crate) used: Vec<UsedResource>,
    pub(crate) writes: bool,
    pub(crate) writes_by_address: bool,
    pub(crate) writes_images: bool,
    pub(crate) group_size: Option<[u32; 3]>,
    pub(crate) from_override: bool,
    pub(crate) override_variant: &'static str,
}

fn classify_override_path(path: Option<&Path>) -> &'static str {
    let Some(p) = path else {
        return "stock";
    };
    const TAGS: [&str; 4] = ["var-lds", "full-rt", "nvidia-od", "counts"];
    for comp in p.components() {
        if let Some(seg) = comp.as_os_str().to_str() {
            for &tag in &TAGS {
                if seg.eq_ignore_ascii_case(tag) {
                    return tag;
                }
            }
        }
    }
    "replace"
}

/// Cumulative translation duration in nanoseconds: `[active_ns, lock_wait_ns]`.
pub(crate) static TRANSLATION_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static INTERN_MAP: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);
/// `[containers, container_bytes, translated, dxil_bytes]`.
static FOOTPRINT_COUNTERS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Translated host DXIL bytes split by stage family: `[0]` = graphics/mesh, `[1]` = compute.
static DXIL_BYTES_BY_KIND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
static DROP_COUNTS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
static QUAD_KILL_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(feature = "diagnostics")]
static LDS_SYNC_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
static CROSS_LANE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Returns `[containers, container_bytes, translations, dxil_bytes]` currently interned.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[inline]
pub(crate) fn retained() -> [u64; 4] {
    std::array::from_fn(|i| FOOTPRINT_COUNTERS[i].load(Ordering::Relaxed))
}

fn shader_hashed(stage: &'static str, bytes: &[u8], digest: blake3::Hash) -> Arc<Shader> {
    let mut guard = INTERN_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    let entry = map.entry(*digest.as_bytes()).or_insert_with(|| {
        FOOTPRINT_COUNTERS[0].fetch_add(1, Ordering::Relaxed);
        FOOTPRINT_COUNTERS[1].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Arc::new(Shader {
            stage,
            hash: digest.to_hex()[..16].to_owned(),
            console_code: bytes.to_vec(),
            translated: OnceLock::new(),
            baseline: OnceLock::new(),
            masked: OnceLock::new(),
            mesh_pixel: OnceLock::new(),
            mesh_baseline: OnceLock::new(),
            mesh_masked: OnceLock::new(),
        })
    });
    Arc::clone(entry)
}

fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let digest = blake3::hash(bytes);
    shader_hashed(stage, bytes, digest)
}

fn resolve_full_rt_twin(
    short_hash: &str,
    stage: &'static str,
) -> Option<(&'static str, Arc<Shader>)> {
    let twin_hash = crate::fullrt::twin(short_hash, stage)?;
    let cached = {
        let guard = INTERN_MAP.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .and_then(|map| map.values().find(|sh| sh.hash == twin_hash).cloned())
    };
    let found =
        cached.or_else(|| created::listed_container(twin_hash).map(|raw| shader(stage, &raw)));
    if found.is_none() {
        tracing::warn!(
            hash = short_hash,
            twin = twin_hash,
            "Full RT twin shader not yet observed in container store; running original shader"
        );
    }
    found.map(|sh| (twin_hash, sh))
}

fn get_or_translate_timed(
    cell: &OnceLock<Option<Translated>>,
    producer: impl FnOnce() -> Option<Translated>,
) -> Option<&Translated> {
    if let Some(ready) = cell.get() {
        return ready.as_ref();
    }
    let start = Instant::now();
    let mut ran_here = false;
    let stored = cell.get_or_init(|| {
        ran_here = true;
        producer()
    });
    let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let slot = if ran_here { 0 } else { 1 };
    TRANSLATION_NS[slot].fetch_add(elapsed_ns, Ordering::Relaxed);
    stored.as_ref()
}

fn get_or_translate_baseline_timed<T>(
    cell: &OnceLock<Option<T>>,
    producer: impl FnOnce() -> Option<T>,
) -> Option<&T> {
    // Failed attempts must leave the cell open for the companion retry.
    // Serialize cold producers for the same cell without adding locks to
    // every Shader. Hot lookups return from the OnceLock before this path.
    static GATES: [Mutex<()>; 256] = [const { Mutex::new(()) }; 256];
    let address = std::ptr::from_ref(cell).addr();
    let gate = &GATES[((address >> 5) ^ (address >> 13)) & (GATES.len() - 1)];
    let start = Instant::now();
    let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
    let ran_here = cell.get().is_none();
    if ran_here && let Some(ready) = producer() {
        let _ = cell.set(Some(ready));
    }
    let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!ran_here)].fetch_add(elapsed_ns, Ordering::Relaxed);
    cell.get()?.as_ref()
}

#[test]
fn d47_space2_failed_baseline_translation_does_not_poison_retries() {
    let cell = OnceLock::new();
    assert_eq!(get_or_translate_baseline_timed(&cell, || None), None);
    assert!(cell.get().is_none());
    let producers = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let got = get_or_translate_baseline_timed(&cell, || {
                    producers.fetch_add(1, Ordering::Relaxed);
                    Some(42)
                });
                assert_eq!(got, Some(&42));
            });
        }
    });
    assert_eq!(producers.load(Ordering::Relaxed), 1);
    assert_eq!(cell.get(), Some(&Some(42)));
}

fn maybe_save_shader_artifacts(
    short_hash: &str,
    stage: &str,
    console_bytes: &[u8],
    translated: &Result<Translated, String>,
) {
    let Some(dir_os) = pegasus_core::env::var_os("PEGASUS_SHADER_SAVE") else {
        return;
    };
    let dir = PathBuf::from(dir_os);
    let _ = std::fs::create_dir_all(&dir);
    let stem = format!("{short_hash}.{stage}");
    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), console_bytes);
    if let Ok(tr) = translated {
        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &tr.host.dxil);
    }
}

impl Shader {
    /// Raw console DXBC container bytes for on-demand variant generation.
    #[inline]
    pub(crate) fn console_code(&self) -> &[u8] {
        &self.console_code
    }

    /// Primary host translation, built lazily on first access.
    #[inline(always)]
    pub(crate) fn translated(&self) -> Option<&Translated> {
        if let Some(ready) = self.translated.get() {
            return ready.as_ref();
        }
        self.translate_primary_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_primary_cold(&self) -> Option<&Translated> {
        let mut standalone = false;
        self.translate_primary(&mut standalone)
    }

    fn translate_primary(&self, standalone: &mut bool) -> Option<&Translated> {
        get_or_translate_timed(&self.translated, || {
            self.run_primary_translation(standalone)
        })
    }

    fn primary_promoted(&self, effective_hash: &str, has_twin: bool) -> bool {
        !has_twin
            && !crate::shader_replace::has_candidate(effective_hash, self.stage)
            && pegasus_shader::emit::promote_enabled_for_stage(
                self.stage,
                &self.hash,
                effective_hash,
            )
    }

    fn run_primary_translation(&self, used_standalone: &mut bool) -> Option<Translated> {
        let span =
            pegasus_tracy::zone!("pipeline::translate_shader", "{} {}", self.stage, self.hash);
        let twin = resolve_full_rt_twin(&self.hash, self.stage);
        let (eff_hash, eff_bytes): (&str, &[u8]) = match &twin {
            Some((h, sh)) => (h, &sh.console_code),
            None => (&self.hash, &self.console_code),
        };

        let promote = self.primary_promoted(eff_hash, twin.is_some());
        let mut outcome = translate_container(eff_bytes, false, promote, false);
        drop(span);

        if let Err(err) = &outcome
            && let Some(fallback) = synthesize_standalone_override(eff_bytes, eff_hash, self.stage)
        {
            tracing::debug!(
                stage = self.stage,
                hash = %self.hash,
                reason = %err,
                "shader translation failed; using standalone .interface replacement"
            );
            outcome = Ok(fallback);
            *used_standalone = true;
        }

        maybe_save_shader_artifacts(&self.hash, self.stage, &self.console_code, &outcome);

        match &mut outcome {
            Ok(tr) => {
                let ov_path = crate::shader_replace::apply(eff_hash, self.stage, &mut tr.host);
                tr.from_override = ov_path.is_some();
                tr.override_variant = classify_override_path(ov_path);
                if *used_standalone && !tr.from_override {
                    outcome = Err(String::from(
                        "untranslatable shader whose standalone replacement was refused",
                    ));
                }
            }
            Err(_) => crate::shader_replace::untranslated(eff_hash, self.stage),
        }

        if twin.is_some() {
            match &outcome {
                Ok(_) => {
                    crate::fullrt::twinned();
                    tracing::info!(
                        hash = %self.hash,
                        twin = eff_hash,
                        "Full RT active: redirected compute program to traced twin"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        hash = %self.hash,
                        twin = eff_hash,
                        reason = %err,
                        "Full RT twin translation failed; dropping dispatches"
                    );
                }
            }
        }

        if crate::fullrt::on() && outcome.is_ok() {
            let stretches = pegasus_shader::emit::full_rt_stretches(eff_bytes);
            if stretches > 0 {
                crate::fullrt::twinned();
                tracing::info!(
                    hash = %self.hash,
                    stretches,
                    "Full RT active: bypassed console RT economy stretches"
                );
            }
        }

        match &outcome {
            Ok(tr) => {
                crate::halves::translated(&self.hash, self.stage, &tr.host);
                #[cfg(feature = "diagnostics")]
                self.tally_diagnostics(tr);
                FOOTPRINT_COUNTERS[2].fetch_add(1, Ordering::Relaxed);
                let dxil_len = tr.host.dxil.len() as u64;
                FOOTPRINT_COUNTERS[3].fetch_add(dxil_len, Ordering::Relaxed);
                DXIL_BYTES_BY_KIND[usize::from(self.stage == "compute")]
                    .fetch_add(dxil_len, Ordering::Relaxed);
                tracing::trace!(
                    stage = self.stage,
                    hash = %self.hash,
                    ud_entries = tr.host.user_data.len(),
                    sampler_count = tr.host.samplers.len(),
                    "shader translation succeeded"
                );
            }
            Err(err) => {
                tracing::warn!(
                    stage = self.stage,
                    hash = %self.hash,
                    reason = %err,
                    "shader translation failed; draws using this stage will be dropped"
                );
            }
        }

        if let Some(reason) = pegasus_shader::emit::live_quads_fell_back() {
            tracing::debug!(
                hash = %self.hash,
                reason = %reason,
                "live-quad kill preservation fell back to immediate discard"
            );
        }

        outcome.ok()
    }

    #[cfg(feature = "diagnostics")]
    fn tally_diagnostics(&self, tr: &Translated) {
        let [kept, elided] = tr.host.lds_meetings;
        if kept + elided > 0 {
            LDS_SYNC_STATS[0].fetch_add(1, Ordering::Relaxed);
            LDS_SYNC_STATS[1].fetch_add(u64::from(kept), Ordering::Relaxed);
            LDS_SYNC_STATS[2].fetch_add(u64::from(elided), Ordering::Relaxed);
            tracing::debug!(
                hash = %self.hash,
                barriers_kept = kept,
                barriers_elided = elided,
                "wave64->2xwave32 LDS sync points recorded"
            );
        }

        if self.stage == "pixel" {
            let kills = pegasus_shader::emit::live_quad_kills(&self.console_code);
            if kills > 0 {
                QUAD_KILL_STATS[0].fetch_add(1, Ordering::Relaxed);
                QUAD_KILL_STATS[1].fetch_add(kills as u64, Ordering::Relaxed);
                tracing::trace!(
                    hash = %self.hash,
                    kill_sites = kills,
                    "pixel shader preserves killed quad lanes"
                );
            }
        }

        for (i, n) in pegasus_shader::emit::lane_reads(&self.console_code)
            .into_iter()
            .enumerate()
        {
            if n > 0 {
                CROSS_LANE_STATS[2 * i].fetch_add(1, Ordering::Relaxed);
                CROSS_LANE_STATS[2 * i + 1].fetch_add(n as u64, Ordering::Relaxed);
            }
        }
    }

    /// Baseline (`space0`/`space1`) translation without `space2` promotion.
    #[inline]
    pub(crate) fn translated_baseline(&self) -> Option<&Translated> {
        if let Some(primary) = self.translated()
            && primary.host.promoted.is_empty()
        {
            return Some(primary);
        }
        if let Some(cached) = self.baseline.get() {
            return cached.as_ref();
        }
        self.translate_baseline_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_baseline_cold(&self) -> Option<&Translated> {
        get_or_translate_baseline_timed(&self.baseline, || {
            let span = pegasus_tracy::zone!(
                "pipeline::translate_shader_baseline",
                "{} {}",
                self.stage,
                self.hash
            );
            let twin = resolve_full_rt_twin(&self.hash, self.stage);
            let (eff_hash, eff_bytes): (&str, &[u8]) = match &twin {
                Some((h, sh)) => (h, &sh.console_code),
                None => (&self.hash, &self.console_code),
            };
            let mut outcome = translate_container(eff_bytes, false, false, false);
            drop(span);
            if let Ok(tr) = &mut outcome {
                let ov_path = crate::shader_replace::apply(eff_hash, self.stage, &mut tr.host);
                tr.from_override = ov_path.is_some();
                tr.override_variant = classify_override_path(ov_path);
                tr.host.promoted.clear();
            }
            outcome.ok()
        })
    }

    /// Quad-sample-masked pixel shader variant, translated lazily on first demand.
    #[inline(always)]
    pub(crate) fn masked_translated(&self) -> Option<&Translated> {
        if let Some(cached) = self.masked.get() {
            return cached.as_ref();
        }
        self.translate_quad_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_quad_cold(&self) -> Option<&Translated> {
        get_or_translate_timed(&self.masked, || {
            if self.stage != "pixel" {
                return None;
            }
            let span = pegasus_tracy::zone!("pipeline::translate_quad_variant", "{}", self.hash);
            let res = translate_container(&self.console_code, true, false, false);
            drop(span);
            match res {
                Ok(tr) => {
                    let early_z = has_console_early_z(&self.console_code);
                    let writes_any = tr.writes || tr.writes_images;
                    tracing::trace!(
                        hash = %self.hash,
                        early_z,
                        has_writes = writes_any,
                        "quad-mask pixel variant translated"
                    );
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_translated(early_z, writes_any);
                    Some(tr)
                }
                Err(err) => {
                    tracing::warn!(
                        hash = %self.hash,
                        reason = %err,
                        "quad-mask pixel variant failed translation; drawing unmasked"
                    );
                    None
                }
            }
        })
    }
    /// Selects the host translation variant matching `(quad, force_baseline, mesh_paired)`.
    /// When `nv_mesh_ps_cbv_mode_tag() == 1` (`MeshOnly` default on NVIDIA), pixel shaders paired
    /// with a mesh shader resolve through the dedicated `USER_ZERO`-scoped cache variants while
    /// vertex-paired pixel shaders and non-NVIDIA/AMD/Intel hosts pay zero extra overhead.
    #[inline(always)]
    pub(crate) fn translated_for(
        &self,
        quad: bool,
        force_baseline: bool,
        mesh_paired: bool,
    ) -> Option<&Translated> {
        if mesh_paired
            && self.stage == "pixel"
            && !self.console_code.is_empty()
            && pegasus_shader::emit::nv_mesh_ps_cbv_mode_tag() == 1
        {
            if quad {
                self.mesh_masked_translated()
            } else if force_baseline {
                self.mesh_baseline_translated()
            } else {
                self.mesh_translated()
            }
        } else if quad {
            self.masked_translated()
        } else if force_baseline {
            self.translated_baseline()
        } else {
            self.translated()
        }
    }

    #[inline(always)]
    fn mesh_translated(&self) -> Option<&Translated> {
        if let Some(cached) = self.mesh_pixel.get() {
            return cached.as_ref();
        }
        self.translate_mesh_primary_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_mesh_primary_cold(&self) -> Option<&Translated> {
        get_or_translate_timed(&self.mesh_pixel, || {
            let span = pegasus_tracy::zone!("pipeline::translate_mesh_ps", "{}", self.hash);
            let promote = self.primary_promoted(&self.hash, false);
            let mut outcome = translate_container(&self.console_code, false, promote, true);
            drop(span);
            if let Ok(tr) = &mut outcome {
                let ov_path = crate::shader_replace::apply(&self.hash, self.stage, &mut tr.host);
                tr.from_override = ov_path.is_some();
                tr.override_variant = classify_override_path(ov_path);
            }
            outcome.ok()
        })
    }

    #[inline(always)]
    fn mesh_baseline_translated(&self) -> Option<&Translated> {
        // A promoted mesh front can require a companion even when its pixel
        // stage has no promoted bindings. Reuse that exact mesh-paired ABI.
        if let Some(Some(primary)) = self.mesh_pixel.get()
            && primary.host.promoted.is_empty()
        {
            return Some(primary);
        }
        if let Some(cached) = self.mesh_baseline.get() {
            return cached.as_ref();
        }
        self.translate_mesh_baseline_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_mesh_baseline_cold(&self) -> Option<&Translated> {
        get_or_translate_baseline_timed(&self.mesh_baseline, || {
            let span =
                pegasus_tracy::zone!("pipeline::translate_mesh_ps_baseline", "{}", self.hash);
            let mut outcome = translate_container(&self.console_code, false, false, true);
            drop(span);
            if let Ok(tr) = &mut outcome {
                let ov_path = crate::shader_replace::apply(&self.hash, self.stage, &mut tr.host);
                tr.from_override = ov_path.is_some();
                tr.override_variant = classify_override_path(ov_path);
                tr.host.promoted.clear();
            }
            outcome.ok()
        })
    }

    #[inline(always)]
    fn mesh_masked_translated(&self) -> Option<&Translated> {
        if let Some(cached) = self.mesh_masked.get() {
            return cached.as_ref();
        }
        self.translate_mesh_quad_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_mesh_quad_cold(&self) -> Option<&Translated> {
        get_or_translate_timed(&self.mesh_masked, || {
            let span = pegasus_tracy::zone!("pipeline::translate_mesh_ps_quad", "{}", self.hash);
            let res = translate_container(&self.console_code, true, false, true);
            drop(span);
            res.ok()
        })
    }
}

fn has_console_early_z(container_bytes: &[u8]) -> bool {
    let Ok(parsed) = Container::parse(container_bytes) else {
        return false;
    };
    let Some(dxil_part) = parsed.part(FourCC::DXIL) else {
        return false;
    };
    let Ok(programs) = pegasus_shader::native_programs(dxil_part.data) else {
        return false;
    };
    programs.iter().any(|p| match (p.stage, &p.io) {
        (
            HwStage::Ps,
            StageIo::Ps {
                db_shader_control, ..
            },
        ) => (db_shader_control & (1 << 12)) != 0 && (db_shader_control & (0b111 | (1 << 8))) == 0,
        _ => false,
    })
}

/// Builds an ephemeral compute `Arc<Shader>` preserving `hash` without touching
/// disk caches or `INTERN_MAP`.
pub(crate) fn synthetic_compute_shader(hash: &str, translated: Translated) -> Arc<Shader> {
    let cell = OnceLock::new();
    let _ = cell.set(Some(translated));
    Arc::new(Shader {
        stage: "compute",
        hash: hash.to_owned(),
        console_code: Vec::new(),
        translated: cell,
        baseline: OnceLock::new(),
        masked: OnceLock::new(),
        mesh_pixel: OnceLock::new(),
        mesh_baseline: OnceLock::new(),
        mesh_masked: OnceLock::new(),
    })
}

/// Retrieves raw console shader bytes by 16-hex short hash from memory or optionally disk.
pub(crate) fn lookup_console_container(short_hash: &str, check_disk: bool) -> Option<Vec<u8>> {
    let hit = {
        let guard = INTERN_MAP.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|map| {
            map.values()
                .find(|sh| sh.hash == short_hash)
                .map(|sh| sh.console_code.clone())
        })
    };
    if hit.is_some() {
        return hit;
    }
    if check_disk {
        created::listed_container(short_hash)
    } else {
        None
    }
}

/// Synthesizes a minimal quad-mask pixel stage for depth-only pipelines.
fn quad_mask_stage(front: &Shader, selected: &Translated) -> Option<Arc<Shader>> {
    let front_dxil = &selected.host.dxil;
    let host_ps = match pegasus_shader::emit::quad_mask_ps(front_dxil) {
        Ok(ps) => ps,
        Err(err) => {
            tracing::warn!(
                front_hash = %front.hash,
                reason = %err,
                "failed synthesizing quad-mask pixel stage"
            );
            return None;
        }
    };
    let cell = OnceLock::new();
    let _ = cell.set(Some(Translated {
        host: host_ps,
        used: Vec::new(),
        writes: false,
        writes_by_address: false,
        writes_images: false,
        group_size: None,
        from_override: false,
        override_variant: "stock",
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        hash: format!("{}-quad-mask", front.hash),
        console_code: Vec::new(),
        translated: cell,
        baseline: OnceLock::new(),
        masked: OnceLock::new(),
        mesh_pixel: OnceLock::new(),
        mesh_baseline: OnceLock::new(),
        mesh_masked: OnceLock::new(),
    }))
}

fn is_primary_hw_stage(stage: HwStage) -> bool {
    matches!(stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs)
}

fn synthesize_standalone_override(
    container_bytes: &[u8],
    hash_hex: &str,
    stage_name: &str,
) -> Option<Translated> {
    let parsed = Container::parse(container_bytes).ok()?;
    let programs = pegasus_shader::native_programs_from_container(&parsed).ok()?;
    let primary = programs.iter().find(|p| is_primary_hw_stage(p.stage))?;
    let host = crate::shader_replace::without_translation(hash_hex, stage_name, primary)?;
    Some(assemble_translated(host, programs))
}

fn translate_container(
    container_bytes: &[u8],
    quad_mask: bool,
    allow_space2: bool,
    mesh_paired_ps: bool,
) -> Result<Translated, String> {
    crate::descriptor::host::probe_view_limit();
    let parsed = Container::parse(container_bytes).map_err(|e| e.to_string())?;
    let programs = match pegasus_shader::native_programs_from_container(&parsed) {
        Ok(progs) => progs,
        Err(_) if parsed.part(FourCC::DXIL).is_none() && parsed.part(FourCC::ACCC).is_none() => {
            Vec::new()
        }
        Err(err) => return Err(err.to_string()),
    };
    let host = if mesh_paired_ps {
        if quad_mask {
            crate::shader_cache::host_shader_mesh_pixel_quad_masked(container_bytes)?
        } else if allow_space2 {
            crate::shader_cache::host_shader_mesh_pixel(container_bytes)?
        } else {
            crate::shader_cache::host_shader_mesh_pixel_baseline(container_bytes)?
        }
    } else if quad_mask {
        crate::shader_cache::host_shader_quad_masked(container_bytes)?
    } else if allow_space2 {
        crate::shader_cache::host_shader(container_bytes)?
    } else {
        crate::shader_cache::host_shader_baseline(container_bytes)?
    };
    Ok(assemble_translated(host, programs))
}

/// Combines a translated [`HostShader`] with static RDNA write and resource usage analysis.
pub(crate) fn assemble_translated(host: HostShader, programs: Vec<NativeProgram>) -> Translated {
    let unknown_empty = programs.is_empty();
    let mut writes_buf = unknown_empty;
    let mut writes_va = unknown_empty;
    let mut writes_img = unknown_empty;
    let mut cs_threads = None;
    let mut primary_used = None;

    for prog in programs {
        let access = inspect_rdna_stores(&prog);
        writes_buf |= access.buffers;
        writes_va |= access.raw_va;
        writes_img |= access.images;
        if let StageIo::Cs(io) = prog.io {
            cs_threads = Some(io.threads);
        }
        if primary_used.is_none() && is_primary_hw_stage(prog.stage) {
            primary_used = Some(prog.used);
        }
    }

    Translated {
        host,
        used: primary_used.unwrap_or_default(),
        writes: writes_buf,
        writes_by_address: writes_va,
        writes_images: writes_img,
        group_size: cs_threads,
        from_override: false,
        override_variant: "stock",
    }
}

struct StoreProfile {
    buffers: bool,
    raw_va: bool,
    images: bool,
}

fn inspect_rdna_stores(prog: &NativeProgram) -> StoreProfile {
    let Ok(instructions) = decode_rdna(&prog.code) else {
        return StoreProfile {
            buffers: true,
            raw_va: true,
            images: true,
        };
    };

    let mut prof = StoreProfile {
        buffers: false,
        raw_va: false,
        images: false,
    };

    for insn in &instructions {
        let op = insn.name();
        match insn.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if op.is_none_or(is_memory_store_op) {
                    prof.buffers = true;
                }
            }
            Encoding::Flat | Encoding::Global | Encoding::Smem => {
                if op.is_none_or(is_memory_store_op) {
                    prof.buffers = true;
                    prof.raw_va = true;
                }
            }
            Encoding::Mimg => {
                if op.is_none_or(|m| m.contains("store") || m.contains("atomic")) {
                    prof.images = true;
                }
            }
            Encoding::Sop1 => {
                if op.is_none_or(|m| matches!(m, "s_setpc_b64" | "s_swappc_b64")) {
                    prof.buffers = true;
                    prof.raw_va = true;
                }
            }
            _ => {}
        }
    }
    prof
}

fn is_memory_store_op(mnemonic: &str) -> bool {
    (mnemonic.contains("store") || mnemonic.contains("atomic")) && !mnemonic.contains("scratch")
}

/// Detects `XboxBvhBuilder.dll` compute pipelines (spilled user data), intercepted at HLE BVH.
fn is_bvh_builder_pipeline(stages: &[Arc<Shader>]) -> bool {
    let [only] = stages else {
        return false;
    };
    if only.stage != "compute" {
        return false;
    }
    let Ok(parsed) = Container::parse(&only.console_code) else {
        return false;
    };
    let Some(dxil) = parsed.part(FourCC::DXIL) else {
        return false;
    };
    pegasus_shader::native_programs(dxil.data)
        .ok()
        .is_some_and(|progs| progs.iter().any(pegasus_shader::spill::is_spilled))
}

/// Emulated `ID3D12PipelineState` object keeping console ABI (`header` at `+0x00`,
/// `packet` at `+0x10`).
#[repr(C)]
struct ConsolePipeline {
    header: Object,
    packet: [u32; 8],
    is_bvh_builder: bool,
    bound_once: AtomicBool,
    primary_pending: Arc<make::Pending>,
    quad_pending: OnceLock<Arc<make::Pending>>,
    shaders: Vec<Arc<Shader>>,
}
const _: () = assert!(offset_of!(ConsolePipeline, packet) == 0x10);

#[inline]
fn pipeline<'a>(ptr: This) -> &'a ConsolePipeline {
    // SAFETY: Internal callers pass only live pointers returned by our pipeline factories.
    unsafe { &*ptr.cast::<ConsolePipeline>() }
}

/// Returns whether `ptr` is an intercepted console BVH-builder compute pipeline.
pub(crate) fn is_builder(ptr: This) -> bool {
    !ptr.is_null() && pipeline(ptr).is_bvh_builder
}

/// Logs the first command-list bind of `ptr` at TRACE level.
pub(crate) fn bound(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let pso = pipeline(ptr);
    if pso.bound_once.swap(true, Ordering::Relaxed) {
        return;
    }
    make::promote_bound(&pso.primary_pending);
    let frame = crate::frame::frame_index();
    for sh in &pso.shaders {
        tracing::trace!(
            pso = ?ptr,
            frame,
            stage = sh.stage,
            bytes = sh.console_code.len(),
            hash = %sh.hash,
            "pipeline first bind"
        );
    }
}

/// Returns the host pipeline for `ptr`, awaiting or queuing compilation if still pending.
pub(crate) fn host_pipeline<'a>(ptr: This) -> Option<&'a host::HostPipeline> {
    if ptr.is_null() {
        return None;
    }
    make::ready(&pipeline(ptr).primary_pending)
}

/// Returns the quad-sample-masked host pipeline variant for `ptr`, queuing it lazily.
pub(crate) fn masked_pipeline<'a>(ptr: This) -> Option<&'a host::HostPipeline> {
    if ptr.is_null() {
        return None;
    }
    let pso = pipeline(ptr);
    if ui_prune::should_skip_ui_quad_variant(&pso.shaders) {
        ui_prune::audit_ui_quad_variant_bound(pso.primary_pending.run_key());
    }
    let pending = pso
        .quad_pending
        .get_or_init(|| make::shared(make::Pending::quad_of(&pso.primary_pending)));
    make::ready(pending)
}

/// Count of queued host pipelines not yet finished.
#[inline]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Returns `[compiled_fresh, loaded_blob, active_workers, queued_waiting]` for overlays.
#[inline]
pub(crate) fn pso_counts() -> [u64; 4] {
    [
        blobs::MADE.load(Ordering::Relaxed),
        blobs::LOADED.load(Ordering::Relaxed),
        make::builds_running(),
        make::waiting(),
    ]
}

/// Lock-free Graphics vs Compute pipeline counts and shader-code heap footprint for Extended HUD.
#[inline]
pub(crate) fn hud_pipeline_stats() -> crate::hud_telemetry::PipelineHeapStats {
    let blob = blobs::hud_metrics();
    let ([gfx_making, cmp_making], [gfx_waiting, cmp_waiting], [res_gfx, res_cmp]) =
        make::hud_counts();
    let dxil_gfx = DXIL_BYTES_BY_KIND[0].load(Ordering::Relaxed);
    let dxil_cmp = DXIL_BYTES_BY_KIND[1].load(Ordering::Relaxed);

    // Prefer exact resident driver PSO blob/DXIL bytes; fall back cleanly to
    // loaded/compiled blob bytes or translated DXIL bytes when residency tallies are zero.
    let gfx_code_bytes = if res_gfx > 0 {
        res_gfx
    } else if blob.gfx_blob_bytes > 0 {
        blob.gfx_blob_bytes
    } else {
        dxil_gfx
    };
    let cmp_code_bytes = if res_cmp > 0 {
        res_cmp
    } else if blob.cmp_blob_bytes > 0 {
        blob.cmp_blob_bytes
    } else {
        dxil_cmp
    };

    crate::hud_telemetry::PipelineHeapStats {
        gfx_ready: blob.gfx_ready,
        cmp_ready: blob.cmp_ready,
        gfx_making,
        cmp_making,
        gfx_waiting,
        cmp_waiting,
        runtime_misses: blob.misses,
        recompiled: blob.recompiled,
        gfx_code_bytes,
        cmp_code_bytes,
        manifest_entries: manifest::entry_count(),
    }
}

fn parse_skip_hashes(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if token.len() == 16 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
            out.push(token.to_ascii_lowercase());
        } else {
            tracing::warn!(
                token,
                "ignoring malformed PEGASUS_SKIP_PIPELINES entry (expected 16 hex chars)"
            );
        }
    }
    out
}

fn skipped_shader(stages: &[Arc<Shader>]) -> Option<&str> {
    static SKIP_LIST: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = SKIP_LIST.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&raw)
    });
    if hashes.is_empty() {
        return None;
    }
    for sh in stages {
        if hashes.iter().any(|target| target == &sh.hash) {
            return Some(sh.hash.as_str());
        }
    }
    None
}

/// Reports whether any shader in `ptr` is skipped via `PEGASUS_SKIP_PIPELINES`.
pub(crate) fn is_skipped(ptr: This) -> bool {
    !ptr.is_null() && skipped_shader(&pipeline(ptr).shaders).is_some()
}

#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(ptr: This) {
    let why = if ptr.is_null() {
        Some(String::from("no pipeline bound"))
    } else {
        let pso = pipeline(ptr);
        if let Some(h) = skipped_shader(&pso.shaders) {
            Some(format!("skipped shader {h}"))
        } else {
            let missing = make::missing(&pso.primary_pending);
            if missing.as_deref() == Some("being made") {
                make::note_dropped(&pso.primary_pending);
            }
            missing
        }
    };
    if let Some(reason) = why {
        note_why_of(ptr, reason);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(reason: String) {
    note_why_of(std::ptr::null_mut(), reason);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(ptr: This, reason: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {reason}");
        if !ptr.is_null() {
            let pso = pipeline(ptr);
            for sh in &pso.shaders {
                line.push_str(" | ");
                line.push_str(&sh.hash);
                if pso.is_bvh_builder {
                    line.push_str(" (bvh-builder)");
                }
            }
        }
        line
    });
    let mut guard = DROP_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    *guard
        .get_or_insert_with(HashMap::new)
        .entry(reason)
        .or_insert(0) += 1;
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let map = DROP_COUNTS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut rows: Vec<(String, u64)> = map.into_iter().flatten().collect();
    rows.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rows
}

fn load_stage_bytecode(stage: &'static str, bc: &Bytecode) -> Option<Arc<Shader>> {
    if bc.code.is_null() || bc.size == 0 {
        return None;
    }
    // SAFETY: Caller supplies a valid bytecode slice of `bc.size` bytes for this COM call.
    let raw = unsafe { std::slice::from_raw_parts(bc.code, bc.size) };
    Some(shader(stage, raw))
}

fn create_pipeline_object(
    shaders: Vec<Arc<Shader>>,
    gfx: Option<Arc<host::TitleGraphics>>,
    mut record: created::PsoRecord,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "creating title pipeline");
    let pending = make::Pending::new(shaders.clone(), gfx);
    let bvh_flag = is_bvh_builder_pipeline(&shaders);

    let shared_handle = if bvh_flag || shaders.is_empty() {
        Arc::new(pending)
    } else {
        for sh in &shaders {
            record.shader(sh);
        }
        created::note(pending.run_key(), &record, &shaders);
        make::created(pending)
    };

    let boxed = Box::new(ConsolePipeline {
        header: Object::new(&PSO_VTABLE),
        packet: [0; 8],
        is_bvh_builder: bvh_flag,
        bound_once: AtomicBool::new(false),
        primary_pending: shared_handle,
        quad_pending: OnceLock::new(),
        shaders,
    });
    object::hand_out(PIPELINE, boxed, iid, &PIPELINE_IIDS, out_obj)
}

/// `ID3D12Device::CreateGraphicsPipelineState`.
pub(crate) extern "system" fn create_graphics(
    _dev: This,
    desc_ptr: *const GraphicsHead,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    // SAFETY: Null pointer returns `E_INVALIDARG`.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages: Vec<Arc<Shader>> = LEGACY_GFX_STAGES
        .iter()
        .zip(&desc.stages)
        .filter_map(|(&name, bc)| load_stage_bytecode(name, bc))
        .collect();
    create_pipeline_object(stages, None, created::PsoRecord::new(false), iid, out_obj)
}

/// `ID3D12Device::CreateComputePipelineState`.
pub(crate) extern "system" fn create_compute(
    _dev: This,
    desc_ptr: *const ComputeHead,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    // SAFETY: Null pointer returns `E_INVALIDARG`.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages: Vec<Arc<Shader>> = load_stage_bytecode("compute", &desc.stage)
        .into_iter()
        .collect();
    create_pipeline_object(stages, None, created::PsoRecord::new(false), iid, out_obj)
}

/// `ID3D12Device::CreateComputePipelineStateX` (vtable offset `0x1f0`).
pub(crate) extern "system" fn create_compute_x(
    dev: This,
    desc_ptr: *const ComputeHead,
    _ext_count: u32,
    _ext_data: *const u8,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    create_compute(dev, desc_ptr, iid, out_obj)
}

struct StreamChunkInfo {
    size: usize,
    stage: Option<&'static str>,
}

fn describe_stream_subobject(tag: u32) -> Option<StreamChunkInfo> {
    let (size, stage) = match tag {
        1 => (24, Some("vertex")),
        2 => (24, Some("pixel")),
        3 => (24, Some("domain")),
        4 => (24, Some("hull")),
        5 => (24, Some("geometry")),
        6 => (24, Some("compute")),
        23 => (24, Some("amplification")),
        24 => (24, Some("mesh")),
        0 | 17 => (16, None),
        12 | 19 => (24, None),
        22 => (32, None),
        7 | 15 => (40, None),
        10 => (48, None),
        11 => (56, None),
        21 => (64, None),
        8 => (336, None),
        9 | 13 | 14 | 16 | 18 | 20 => (8, None),
        _ => return None,
    };
    Some(StreamChunkInfo { size, stage })
}

fn checked_chunk_end(offset: usize, chunk_len: usize, total_len: usize) -> Option<usize> {
    offset
        .checked_add(chunk_len)
        .filter(|&end| end <= total_len)
}

/// `ID3D12Device2::CreatePipelineState` (pipeline state subobject stream).
pub(crate) extern "system" fn create_stream(
    _dev: This,
    desc_ptr: *const StreamDesc,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    // SAFETY: Null pointer returns `E_INVALIDARG`.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.data_ptr.is_null() {
        return E_INVALIDARG;
    }

    let mut stages = Vec::new();
    let mut gfx = host::TitleGraphics::default();
    let mut rec = created::PsoRecord::new(true);
    let mut pos = 0usize;

    while desc.byte_len.saturating_sub(pos) >= 8 {
        // SAFETY: Verified at least 8 bytes remain in stream buffer.
        let tag = unsafe { desc.data_ptr.add(pos).cast::<u32>().read_unaligned() };
        let Some(chunk) = describe_stream_subobject(tag) else {
            tracing::warn!(
                subobject_tag = tag,
                offset = pos,
                "encountered unknown pipeline stream subobject; stopping stream parse"
            );
            break;
        };
        let Some(next_pos) = checked_chunk_end(pos, chunk.size, desc.byte_len) else {
            tracing::warn!(
                subobject_tag = tag,
                offset = pos,
                subobject_bytes = chunk.size,
                stream_bytes = desc.byte_len,
                "truncated pipeline stream subobject; rejecting stream"
            );
            return E_INVALIDARG;
        };

        // SAFETY: Verified `[pos..next_pos]` lies inside `desc.data_ptr`.
        let sub_ptr = unsafe { desc.data_ptr.add(pos) };
        if let Some(stage_label) = chunk.stage {
            // SAFETY: Shader subobject stores `D3D12_SHADER_BYTECODE` at `+8`.
            let bc = unsafe { &*sub_ptr.add(8).cast::<Bytecode>() };
            if let Some(sh) = load_stage_bytecode(stage_label, bc) {
                stages.push(sh);
            }
        }
        // SAFETY: Complete stream subobject of type `tag` spanning `chunk.size` bytes.
        unsafe {
            if gfx.read(tag, sub_ptr) {
                rec.subobject(tag, sub_ptr, chunk.size);
            }
        }
        pos = next_pos;
    }

    create_pipeline_object(stages, Some(Arc::new(gfx)), rec, iid, out_obj)
}

extern "system" fn com_query_pso(ptr: This, riid: *const Iid, pp_out: *mut This) -> HRESULT {
    let hit = object::is(riid, &PIPELINE_IIDS).then_some(ptr);
    object::answer(PIPELINE, riid, hit, pp_out)
}

extern "system" fn release(ptr: This) -> u32 {
    object::release_boxed::<ConsolePipeline>(ptr)
}

extern "system" fn get_information_x(
    _this: This,
    _info: u32,
    _extra_options: u64,
    pp_blob: *mut This,
) -> HRESULT {
    if !pp_blob.is_null() {
        // SAFETY: caller provides a writable `ID3DBlob**` out pointer.
        unsafe { *pp_blob = std::ptr::null() };
    }
    object::E_NOTIMPL
}

const fn build_pso_vtable() -> Table<24> {
    let mut slots = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    slots[0] = com_query_pso as *const ();
    slots[2] = release as *const ();
    slots[7] = object::parent_device as *const ();
    // `ID3D12PipelineState::GetInformationX` (Xbox D3D12.X slot 11, offset 0x58).
    slots[11] = get_information_x as *const ();
    Table(slots)
}

static PSO_VTABLE: Table<24> = build_pso_vtable();

#[inline]
pub(crate) fn schedule_catalog_save() {
    blobs::schedule_catalog_flush();
}

#[inline]
pub(crate) fn removal_note() -> String {
    blobs::in_flight_summary()
}

pub fn stacks_at_stall(dump_fn: fn()) {
    crate::stall::stacks_with(dump_fn);
}

pub fn use_pipeline_cache(cache_dir: PathBuf) {
    blobs::use_pipeline_cache(cache_dir);
}

pub fn feed_watchdog_at(heartbeat_addr: usize) {
    make::feed_watchdog_at(heartbeat_addr);
}

#[inline]
pub fn input_held() -> bool {
    make::input_held()
}

#[inline]
pub fn block_until_built() {
    make::block_until_built();
}

#[inline]
pub(crate) fn set_up_cache_env() {
    blobs::set_up_host_cache();
}

#[inline]
pub fn save_pipeline_cache() {
    make::shutdown();
    blobs::settle_writes();
    blobs::write_catalogs();
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn blob_totals_report() {
    blobs::diagnostics_summary();
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn lds_sync_report() {
    tracing::debug!(
        shaders = LDS_SYNC_STATS[0].load(Ordering::Relaxed),
        barriers_kept = LDS_SYNC_STATS[1].load(Ordering::Relaxed),
        barriers_elided = LDS_SYNC_STATS[2].load(Ordering::Relaxed),
        "wave64->2xwave32 LDS synchronization totals"
    );
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn cross_lane_report() {
    let read = |idx: usize| CROSS_LANE_STATS[idx].load(Ordering::Relaxed);
    tracing::debug!(
        quad_ps_shaders = read(0),
        quad_ps_ops = read(1),
        cs_grad_shaders = read(2),
        cs_grad_ops = read(3),
        cs_bpermute_shaders = read(4),
        cs_bpermute_ops = read(5),
        "cross-lane emulation totals"
    );
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn kill_sites_report() {
    tracing::debug!(
        pixel_shaders = QUAD_KILL_STATS[0].load(Ordering::Relaxed),
        kill_sites = QUAD_KILL_STATS[1].load(Ordering::Relaxed),
        "live-quad kill preservation totals"
    );
}

// Stream bounds checking and skip-list parsing unit tests.
#[cfg(test)]
mod unit_tests {
    use super::{checked_chunk_end, parse_skip_hashes};

    #[test]
    fn stream_bounds_reject_truncation_and_overflow() {
        assert_eq!(checked_chunk_end(0, 8, 8), Some(8));
        assert_eq!(checked_chunk_end(8, 8, 16), Some(16));
        assert_eq!(checked_chunk_end(8, 9, 16), None);
        assert_eq!(checked_chunk_end(usize::MAX, 1, usize::MAX), None);
        assert_eq!(checked_chunk_end(usize::MAX - 3, 8, usize::MAX), None);
    }

    #[test]
    fn skip_list_parser_normalizes_valid_hex_tokens() {
        let hashes = parse_skip_hashes("0123456789ABCDEF, invalid , fedcba9876543210, 1234");
        assert_eq!(hashes, vec!["0123456789abcdef", "fedcba9876543210"]);
    }
}
