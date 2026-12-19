//! Xbox Series (`D3D12.X`) pipeline state objects and shared shader translation registry.
//!
//! Title pipeline creations (`CreateGraphicsPipelineState`, `CreateComputePipelineState`,
//! `CreateComputePipelineStateX`, and `CreatePipelineState` stream descriptions) intern
//! shader containers by full BLAKE3 content hash, decode stream graphics state, record
//! recipes for future warm starts, and enqueue asynchronous host PSO compilation via [`make`].
//!
//! Each COM `Pipeline` object retains the exact console object layout (`packet` at `+0x10`)
//! with zeroed inline command packets because command-list put limits remain zeroed.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pegasus_shader::emit::HostShader;
use pegasus_shader::gfx10::{Encoding, decode as decode_rdna};
use pegasus_shader::native::StageIo;
use pegasus_shader::{Container, FourCC, HwStage, NativeProgram, UsedResource};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

mod blobs;
mod created;
pub(crate) mod dxcache_trim;
pub(crate) mod host;
mod make;
mod manifest;
pub(crate) mod samplers;
pub(crate) mod seh_guard;

pub use make::keep_pso_resident;
pub use manifest::static_shader_abi_hex;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const GRAPHICS_STAGE_NAMES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// Content-deduplicated console shader container with lazy host DXIL translation.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    console_code: Vec<u8>,
    translated: OnceLock<Option<Translated>>,
    baseline: OnceLock<Option<Translated>>,
    masked: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Translated host shader paired with static RDNA store/resource analysis.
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

fn classify_override_variant(path: Option<&std::path::Path>) -> &'static str {
    let Some(p) = path else {
        return "stock";
    };
    for comp in p.components() {
        let Some(name) = comp.as_os_str().to_str() else {
            continue;
        };
        if name.eq_ignore_ascii_case("no-local-exposure") {
            return "no-local-exposure";
        }
        if name.eq_ignore_ascii_case("var-lds") {
            return "var-lds";
        }
        if name.eq_ignore_ascii_case("full-rt") {
            return "full-rt";
        }
        if name.eq_ignore_ascii_case("nvidia-od") {
            return "nvidia-od";
        }
        if name.eq_ignore_ascii_case("counts") {
            return "counts";
        }
    }
    "replace"
}

/// Cumulative translation time in nanoseconds: `[active_work_ns, contended_wait_ns]`.
pub(crate) static TRANSLATION_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static SHADER_INTERN_TABLE: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);
/// `[containers_count, containers_bytes, translated_count, translated_dxil_bytes]`.
static MEMORY_TALLY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
static DROP_REASONS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
static STAT_LIVE_QUADS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(feature = "diagnostics")]
static STAT_LDS_MEETINGS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
static STAT_LANE_READS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Returns `[containers, container_bytes, translations, dxil_bytes]` retained in memory.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[inline]
pub(crate) fn retained() -> [u64; 4] {
    [
        MEMORY_TALLY[0].load(Ordering::Relaxed),
        MEMORY_TALLY[1].load(Ordering::Relaxed),
        MEMORY_TALLY[2].load(Ordering::Relaxed),
        MEMORY_TALLY[3].load(Ordering::Relaxed),
    ]
}

fn shader(stage: &'static str, raw_bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, raw_bytes, blake3::hash(raw_bytes))
}

fn shader_hashed(stage: &'static str, raw_bytes: &[u8], full_digest: blake3::Hash) -> Arc<Shader> {
    let mut table = SHADER_INTERN_TABLE
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let map = table.get_or_insert_with(HashMap::new);
    map.entry(*full_digest.as_bytes())
        .or_insert_with(|| {
            MEMORY_TALLY[0].fetch_add(1, Ordering::Relaxed);
            MEMORY_TALLY[1].fetch_add(raw_bytes.len() as u64, Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full_digest.to_hex()[..16].to_owned(),
                console_code: raw_bytes.to_vec(),
                translated: OnceLock::new(),
                baseline: OnceLock::new(),
                masked: OnceLock::new(),
            })
        })
        .clone()
}

fn resolve_full_rt_twin(
    program_hash: &str,
    stage_name: &'static str,
) -> Option<(&'static str, Arc<Shader>)> {
    let twin_hash = crate::fullrt::twin(program_hash, stage_name)?;
    let in_memory = SHADER_INTERN_TABLE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|map| map.values().find(|entry| entry.hash == twin_hash).cloned());
    let resolved = in_memory
        .or_else(|| created::listed_container(twin_hash).map(|bytes| shader(stage_name, &bytes)));
    if resolved.is_none() {
        tracing::warn!(
            hash = program_hash,
            twin = twin_hash,
            "Full RT twin shader not yet observed in container store; running original shader"
        );
    }
    resolved.map(|sh| (twin_hash, sh))
}

fn init_timed_slot(
    slot: &OnceLock<Option<Translated>>,
    build: impl FnOnce() -> Option<Translated>,
) -> Option<&Translated> {
    if let Some(existing) = slot.get() {
        return existing.as_ref();
    }
    let started = Instant::now();
    let mut built_locally = false;
    let value = slot.get_or_init(|| {
        built_locally = true;
        build()
    });
    let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let bucket = usize::from(!built_locally);
    TRANSLATION_NS[bucket].fetch_add(elapsed_ns, Ordering::Relaxed);
    value.as_ref()
}

impl Shader {
    /// Returns the raw console DXBC container bytes for on-demand variant translation.
    #[inline]
    pub(crate) fn console_code(&self) -> &[u8] {
        &self.console_code
    }

    /// Returns the translated host shader, translating and caching it on first access.
    #[inline(always)]
    pub(crate) fn translated(&self) -> Option<&Translated> {
        if let Some(cached) = self.translated.get() {
            return cached.as_ref();
        }
        self.translate_cold()
    }

    #[cold]
    #[inline(never)]
    fn translate_cold(&self) -> Option<&Translated> {
        init_timed_slot(&self.translated, || self.perform_primary_translation())
    }

    fn perform_primary_translation(&self) -> Option<Translated> {
        let tracy =
            pegasus_tracy::zone!("pipeline::translate_shader", "{} {}", self.stage, self.hash);
        let twin_match = resolve_full_rt_twin(&self.hash, self.stage);
        let (effective_hash, effective_container): (&str, &[u8]) = match &twin_match {
            Some((twin_h, twin_shader)) => (twin_h, &twin_shader.console_code),
            None => (&self.hash, &self.console_code),
        };

        let allow_space2 = twin_match.is_none()
            && !crate::shader_replace::has_candidate(effective_hash, self.stage)
            && pegasus_shader::emit::promote_enabled_for_stage(
                self.stage,
                &self.hash,
                effective_hash,
            );
        let mut outcome = translate_container(effective_container, false, allow_space2);
        drop(tracy);

        let mut standalone_fallback = false;
        if let Err(err) = &outcome
            && let Some(synthesized) =
                build_standalone_replacement(effective_container, effective_hash, self.stage)
        {
            tracing::debug!(
                stage = self.stage,
                hash = %self.hash,
                reason = %err,
                "shader translation failed; using standalone .interface replacement"
            );
            outcome = Ok(synthesized);
            standalone_fallback = true;
        }

        if let Some(dump_dir) = pegasus_core::env::var_os("PEGASUS_SHADER_SAVE") {
            let out_dir = PathBuf::from(dump_dir);
            let _ = std::fs::create_dir_all(&out_dir);
            let stem = format!("{}.{}", self.hash, self.stage);
            let _ = std::fs::write(out_dir.join(format!("{stem}.cdxil")), &self.console_code);
            if let Ok(tr) = &outcome {
                let _ = std::fs::write(out_dir.join(format!("{stem}.dxil")), &tr.host.dxil);
            }
        }

        match &mut outcome {
            Ok(tr) => {
                let replaced_path =
                    crate::shader_replace::apply(effective_hash, self.stage, &mut tr.host);
                tr.from_override = replaced_path.is_some();
                tr.override_variant = classify_override_variant(replaced_path.as_deref());
                if standalone_fallback && !tr.from_override {
                    outcome = Err(
                        "untranslatable shader whose standalone replacement was refused".to_owned(),
                    );
                }
            }
            Err(_) => crate::shader_replace::untranslated(effective_hash, self.stage),
        }

        if twin_match.is_some() {
            match &outcome {
                Ok(_) => {
                    crate::fullrt::twinned();
                    tracing::info!(
                        hash = %self.hash,
                        twin = effective_hash,
                        "Full RT active: redirected compute program to traced twin"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        hash = %self.hash,
                        twin = effective_hash,
                        reason = %err,
                        "Full RT twin translation failed; dropping dispatches"
                    );
                }
            }
        }

        if crate::fullrt::on() && outcome.is_ok() {
            let stretches = pegasus_shader::emit::full_rt_stretches(effective_container);
            if stretches > 0 {
                crate::fullrt::twinned();
                tracing::info!(
                    hash = %self.hash,
                    stretches,
                    "Full RT active: bypassed console RT economy stretches"
                );
            }
        }

        if let Ok(tr) = &outcome {
            crate::halves::translated(&self.hash, self.stage, &tr.host);
            #[cfg(feature = "diagnostics")]
            self.record_translation_diagnostics(tr);
            MEMORY_TALLY[2].fetch_add(1, Ordering::Relaxed);
            MEMORY_TALLY[3].fetch_add(tr.host.dxil.len() as u64, Ordering::Relaxed);
        }

        match &outcome {
            Ok(tr) => tracing::trace!(
                stage = self.stage,
                hash = %self.hash,
                ud_entries = tr.host.user_data.len(),
                sampler_count = tr.host.samplers.len(),
                "shader translation succeeded"
            ),
            Err(err) => tracing::warn!(
                stage = self.stage,
                hash = %self.hash,
                reason = %err,
                "shader translation failed; draws using this stage will be dropped"
            ),
        }

        if let Some(fallback_reason) = pegasus_shader::emit::live_quads_fell_back() {
            tracing::debug!(
                hash = %self.hash,
                reason = %fallback_reason,
                "live-quad kill preservation fell back to immediate discard"
            );
        }

        outcome.ok()
    }

    #[cfg(feature = "diagnostics")]
    fn record_translation_diagnostics(&self, tr: &Translated) {
        let [barriers_kept, barriers_elided] = tr.host.lds_meetings;
        if barriers_kept + barriers_elided > 0 {
            STAT_LDS_MEETINGS[0].fetch_add(1, Ordering::Relaxed);
            STAT_LDS_MEETINGS[1].fetch_add(u64::from(barriers_kept), Ordering::Relaxed);
            STAT_LDS_MEETINGS[2].fetch_add(u64::from(barriers_elided), Ordering::Relaxed);
            tracing::debug!(
                hash = %self.hash,
                barriers_kept,
                barriers_elided,
                "wave64->2xwave32 LDS sync points recorded"
            );
        }

        let pixel_stage = self.stage == "pixel";
        if pixel_stage {
            let kill_sites = pegasus_shader::emit::live_quad_kills(&self.console_code);
            if kill_sites > 0 {
                STAT_LIVE_QUADS[0].fetch_add(1, Ordering::Relaxed);
                STAT_LIVE_QUADS[1].fetch_add(kill_sites as u64, Ordering::Relaxed);
                tracing::trace!(hash = %self.hash, kill_sites, "pixel shader preserves killed quad lanes");
            }
        }

        for (kind_idx, count) in pegasus_shader::emit::lane_reads(&self.console_code)
            .into_iter()
            .enumerate()
        {
            if count > 0 {
                STAT_LANE_READS[2 * kind_idx].fetch_add(1, Ordering::Relaxed);
                STAT_LANE_READS[2 * kind_idx + 1].fetch_add(count as u64, Ordering::Relaxed);
            }
        }
    }

    /// Returns the baseline (`space0`/`space1`-only) translation of this shader.
    /// Reuses the primary translation directly when it has no promoted `space2` bindings.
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
        init_timed_slot(&self.baseline, || {
            let tracy = pegasus_tracy::zone!(
                "pipeline::translate_shader_baseline",
                "{} {}",
                self.stage,
                self.hash
            );
            let twin_match = resolve_full_rt_twin(&self.hash, self.stage);
            let (effective_hash, effective_container): (&str, &[u8]) = match &twin_match {
                Some((twin_h, twin_shader)) => (twin_h, &twin_shader.console_code),
                None => (&self.hash, &self.console_code),
            };
            let mut outcome = translate_container(effective_container, false, false);
            drop(tracy);
            if let Ok(tr) = &mut outcome {
                let replaced_path =
                    crate::shader_replace::apply(effective_hash, self.stage, &mut tr.host);
                tr.from_override = replaced_path.is_some();
                tr.override_variant = classify_override_variant(replaced_path.as_deref());
                tr.host.promoted.clear();
            }
            outcome.ok()
        })
    }

    /// Returns the quad-sample-masked pixel shader variant, built lazily on first use.
    #[inline(always)]
    pub(crate) fn masked_translated(&self) -> Option<&Translated> {
        if let Some(cached) = self.masked.get() {
            return cached.as_ref();
        }
        self.quad_translate_cold()
    }

    #[cold]
    #[inline(never)]
    fn quad_translate_cold(&self) -> Option<&Translated> {
        init_timed_slot(&self.masked, || {
            let pixel_stage = self.stage == "pixel";
            if !pixel_stage {
                return None;
            }
            let tracy = pegasus_tracy::zone!("pipeline::translate_quad_variant", "{}", self.hash);
            let result = translate_container(&self.console_code, true, false);
            drop(tracy);
            match result {
                Ok(tr) => {
                    let early_z = console_early_depth_enabled(&self.console_code);
                    let has_writes = tr.writes || tr.writes_images;
                    tracing::trace!(
                        hash = %self.hash,
                        early_z,
                        has_writes,
                        "quad-mask pixel variant translated"
                    );
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_translated(early_z, has_writes);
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
}

fn console_early_depth_enabled(container_bytes: &[u8]) -> bool {
    let Some(progs) = Container::parse(container_bytes)
        .ok()
        .and_then(|parsed| pegasus_shader::native_programs(parsed.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    progs.iter().any(|prog| {
        matches!(
            (prog.stage, &prog.io),
            (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
                if (db_shader_control & (1 << 12)) != 0
                    && (db_shader_control & (0b111 | (1 << 8))) == 0
        )
    })
}

/// Wraps an already-translated compute shader in an ephemeral `Arc<Shader>`
/// preserving its canonical 16-hex `hash` without touching disk caches or
/// `SHADER_INTERN_TABLE`.
pub(crate) fn synthetic_compute_shader(hash: &str, translated: Translated) -> Arc<Shader> {
    let translated_cell = OnceLock::new();
    let _ = translated_cell.set(Some(translated));
    Arc::new(Shader {
        stage: "compute",
        hash: hash.to_owned(),
        console_code: Vec::new(),
        translated: translated_cell,
        baseline: OnceLock::new(),
        masked: OnceLock::new(),
    })
}

/// Looks up a console shader container by 16-hex short hash: first from the
/// in-memory `SHADER_INTERN_TABLE`, then optionally from `created-shaders.bin`
/// on disk (read-only).
pub(crate) fn lookup_console_container(
    short_hash: &str,
    search_disk_store: bool,
) -> Option<Vec<u8>> {
    let in_memory = SHADER_INTERN_TABLE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|map| {
            map.values()
                .find(|entry| entry.hash == short_hash)
                .map(|entry| entry.console_code.clone())
        });
    if in_memory.is_some() {
        return in_memory;
    }
    if search_disk_store {
        created::listed_container(short_hash)
    } else {
        None
    }
}

/// Synthesizes a minimal quad-mask pixel stage for depth-only pipelines lacking a pixel shader.
pub(crate) fn quad_mask_stage(front_stage: &Shader) -> Option<Arc<Shader>> {
    let host_ps = match pegasus_shader::emit::quad_mask_ps(&front_stage.translated()?.host.dxil) {
        Ok(ps) => ps,
        Err(err) => {
            tracing::warn!(
                front_hash = %front_stage.hash,
                reason = %err,
                "failed synthesizing quad-mask pixel stage"
            );
            return None;
        }
    };

    let translated_cell = OnceLock::new();
    let _ = translated_cell.set(Some(Translated {
        host: host_ps,
        used: Vec::new(),
        writes: false,
        writes_by_address: false,
        writes_images: false,
        group_size: None,
        from_override: false,
        override_variant: "stock",
    }));

    let synthesized = Shader {
        stage: "pixel",
        hash: format!("{}-quad-mask", front_stage.hash),
        console_code: Vec::new(),
        translated: translated_cell,
        baseline: OnceLock::new(),
        masked: OnceLock::new(),
    };
    Some(Arc::new(synthesized))
}

fn build_standalone_replacement(
    container_bytes: &[u8],
    hash_hex: &str,
    stage_tag: &str,
) -> Option<Translated> {
    let parsed = Container::parse(container_bytes).ok()?;
    let dxil_sec = parsed.part(FourCC::DXIL)?;
    let progs = pegasus_shader::native_programs(dxil_sec.data).ok()?;
    let target = progs.iter().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
        )
    })?;
    let host = crate::shader_replace::without_translation(hash_hex, stage_tag, target)?;
    Some(assemble_translated(host, progs))
}

fn translate_container(
    container_bytes: &[u8],
    quad_mask: bool,
    allow_space2: bool,
) -> Result<Translated, String> {
    crate::descriptor::host::probe_view_limit();
    let parsed = Container::parse(container_bytes).map_err(|err| err.to_string())?;
    let progs = match parsed.part(FourCC::DXIL) {
        Some(sec) => pegasus_shader::native_programs(sec.data).map_err(|err| err.to_string())?,
        None => Vec::new(),
    };
    let host = if quad_mask {
        crate::shader_cache::host_shader_quad_masked(container_bytes)?
    } else if allow_space2 {
        crate::shader_cache::host_shader(container_bytes)?
    } else {
        crate::shader_cache::host_shader_baseline(container_bytes)?
    };
    Ok(assemble_translated(host, progs))
}

pub(crate) fn assemble_translated(host: HostShader, progs: Vec<NativeProgram>) -> Translated {
    let mut writes_buffers = progs.is_empty();
    let mut writes_raw_va = progs.is_empty();
    let mut writes_textures = progs.is_empty();
    let mut group_threads = None;

    for prog in &progs {
        let flags = classify_rdna_writes(prog);
        writes_buffers |= flags.buffer_or_global;
        writes_raw_va |= flags.raw_address;
        writes_textures |= flags.image_uav;
        if let StageIo::Cs(cs_io) = prog.io {
            group_threads = Some(cs_io.threads);
        }
    }

    let used_resources = progs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();

    Translated {
        host,
        used: used_resources,
        writes: writes_buffers,
        writes_by_address: writes_raw_va,
        writes_images: writes_textures,
        group_size: group_threads,
        from_override: false,
        override_variant: "stock",
    }
}

struct WriteCapabilities {
    buffer_or_global: bool,
    raw_address: bool,
    image_uav: bool,
}

fn classify_rdna_writes(prog: &NativeProgram) -> WriteCapabilities {
    let Ok(insns) = decode_rdna(&prog.code) else {
        return WriteCapabilities {
            buffer_or_global: true,
            raw_address: true,
            image_uav: true,
        };
    };

    let mut caps = WriteCapabilities {
        buffer_or_global: false,
        raw_address: false,
        image_uav: false,
    };

    for insn in &insns {
        let mnemonic = insn.name();
        match insn.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if mnemonic.is_none_or(is_non_scratch_write) {
                    caps.buffer_or_global = true;
                }
            }
            Encoding::Flat | Encoding::Global | Encoding::Smem => {
                if mnemonic.is_none_or(is_non_scratch_write) {
                    caps.buffer_or_global = true;
                    caps.raw_address = true;
                }
            }
            Encoding::Mimg => {
                if mnemonic.is_none_or(|m| m.contains("store") || m.contains("atomic")) {
                    caps.image_uav = true;
                }
            }
            Encoding::Sop1 => {
                if mnemonic.is_none_or(|m| matches!(m, "s_setpc_b64" | "s_swappc_b64")) {
                    caps.buffer_or_global = true;
                    caps.raw_address = true;
                }
            }
            _ => {}
        }
    }
    caps
}

fn is_non_scratch_write(mnemonic: &str) -> bool {
    (mnemonic.contains("store") || mnemonic.contains("atomic")) && !mnemonic.contains("scratch")
}

/// Identifies `XboxBvhBuilder.dll` compute pipelines (spilled user-data tables), which are
/// intercepted at the HLE BVH layer and never compiled on the host GPU.
fn is_bvh_builder_pipeline(stages: &[Arc<Shader>]) -> bool {
    let [single] = stages else {
        return false;
    };
    if single.stage != "compute" {
        return false;
    }
    let Ok(parsed) = Container::parse(&single.console_code) else {
        return false;
    };
    parsed
        .part(FourCC::DXIL)
        .and_then(|sec| pegasus_shader::native_programs(sec.data).ok())
        .is_some_and(|progs| progs.iter().any(pegasus_shader::spill::is_spilled))
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    shaders: Vec<Arc<Shader>>,
    bound: AtomicBool,
    host: Arc<make::Pending>,
    masked_host: OnceLock<Arc<make::Pending>>,
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: caller passes a live COM pointer returned by one of our pipeline creation entrypoints.
    unsafe { &*this.cast::<Pipeline>() }
}

/// Returns whether the title pipeline `this` belongs to the console BVH builder DLL.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Records the first command-list bind of `this` at trace level.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let obj = pipeline(this);
    if obj.bound.swap(true, Ordering::Relaxed) {
        return;
    }
    let frame_idx = crate::frame::frame_index();
    for sh in &obj.shaders {
        tracing::trace!(
            pso = ?this,
            frame = frame_idx,
            stage = sh.stage,
            bytes = sh.console_code.len(),
            hash = %sh.hash,
            "pipeline first bind"
        );
    }
}

/// Returns the ready host pipeline for `this`, waiting or queuing compilation as needed.
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Returns the quad-sample-masked host pipeline variant for `this`, queuing it on first ask.
pub(crate) fn masked_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let obj = pipeline(this);
    let pending = obj
        .masked_host
        .get_or_init(|| make::shared(make::Pending::quad_of(&obj.host)));
    make::ready(pending)
}

/// Number of host pipelines queued and not yet finished.
#[inline]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Returns `[compiled_fresh, loaded_blob, active_making, queued_waiting]` for the perf overlay.
#[inline]
pub(crate) fn pso_counts() -> [u64; 4] {
    [
        blobs::MADE.load(Ordering::Relaxed),
        blobs::LOADED.load(Ordering::Relaxed),
        make::builds_running(),
        make::waiting(),
    ]
}

fn parse_skip_list(raw: &str) -> Vec<String> {
    let mut parsed = Vec::new();
    for entry in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if entry.len() == 16 && entry.bytes().all(|b| b.is_ascii_hexdigit()) {
            parsed.push(entry.to_ascii_lowercase());
        } else {
            tracing::warn!(
                token = entry,
                "ignoring malformed PEGASUS_SKIP_PIPELINES entry (expected 16 hex chars)"
            );
        }
    }
    parsed
}

fn skipped_shader(stages: &[Arc<Shader>]) -> Option<&str> {
    static SKIP_SET: OnceLock<Vec<String>> = OnceLock::new();
    let list = SKIP_SET.get_or_init(|| {
        let env_val = pegasus_core::env::var("PEGASUS_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_list(&env_val)
    });
    if list.is_empty() {
        return None;
    }
    stages
        .iter()
        .find(|sh| list.iter().any(|h| h == &sh.hash))
        .map(|sh| sh.hash.as_str())
}

/// Returns whether any stage of `this` is excluded via `PEGASUS_SKIP_PIPELINES`.
pub(crate) fn is_skipped(this: This) -> bool {
    let listed = !this.is_null();
    listed && skipped_shader(&pipeline(this).shaders).is_some()
}

#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let reason = if this.is_null() {
        Some("no pipeline bound".to_owned())
    } else {
        let obj = pipeline(this);
        if let Some(hash_str) = skipped_shader(&obj.shaders) {
            Some(format!("skipped shader {hash_str}"))
        } else {
            let missing_why = make::missing(&obj.host);
            if missing_why.as_deref() == Some("being made") {
                make::note_dropped(&obj.host);
            }
            missing_why
        }
    };
    if let Some(text) = reason {
        note_why_of(this, text);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(reason: String) {
    note_why_of(std::ptr::null_mut(), reason);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, reason: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {reason}");
        if !this.is_null() {
            let obj = pipeline(this);
            for sh in &obj.shaders {
                line += " | ";
                line += &sh.hash;
                if obj.builder {
                    line.push_str(" (bvh-builder)");
                }
            }
        }
        line
    });
    let mut table = DROP_REASONS.lock().unwrap_or_else(|p| p.into_inner());
    *table
        .get_or_insert_with(HashMap::new)
        .entry(reason)
        .or_default() += 1;
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drained = DROP_REASONS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take();
    let mut entries: Vec<(String, u64)> = drained.into_iter().flatten().collect();
    entries.sort_unstable_by(|lhs, rhs| rhs.1.cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    entries
}

fn intern_bytecode(stage: &'static str, bc: &Bytecode) -> Option<Arc<Shader>> {
    if bc.code.is_null() || bc.size == 0 {
        return None;
    }
    // SAFETY: caller supplies a valid bytecode buffer of `bc.size` bytes for the duration of the call.
    let bytes = unsafe { std::slice::from_raw_parts(bc.code, bc.size) };
    Some(shader(stage, bytes))
}

fn finalize_pipeline(
    stages: Vec<Arc<Shader>>,
    gfx_state: Option<Arc<host::TitleGraphics>>,
    mut catalog_rec: created::PsoRecord,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    tracing::trace!(?stages, "creating title pipeline");
    let pending = make::Pending::new(stages.clone(), gfx_state);
    let bvh_builder = is_bvh_builder_pipeline(&stages);

    let shared_pending = if bvh_builder || stages.is_empty() {
        Arc::new(pending)
    } else {
        for sh in &stages {
            catalog_rec.shader(sh);
        }
        created::note(pending.run_key(), &catalog_rec, &stages);
        make::created(pending)
    };

    let boxed = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        shaders: stages,
        bound: AtomicBool::new(false),
        host: shared_pending,
        masked_host: OnceLock::new(),
        builder: bvh_builder,
    });
    object::hand_out(PIPELINE, boxed, iid, &PIPELINE_IIDS, out_obj)
}

/// `ID3D12Device::CreateGraphicsPipelineState`.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc_ptr: *const GraphicsHead,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    // SAFETY: title provides descriptor pointer; null returns E_INVALIDARG.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages: Vec<Arc<Shader>> = GRAPHICS_STAGE_NAMES
        .iter()
        .zip(&desc.stages)
        .filter_map(|(&name, bc)| intern_bytecode(name, bc))
        .collect();
    finalize_pipeline(stages, None, created::PsoRecord::new(false), iid, out_obj)
}

/// `ID3D12Device::CreateComputePipelineState`.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc_ptr: *const ComputeHead,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    // SAFETY: title provides descriptor pointer; null returns E_INVALIDARG.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages: Vec<Arc<Shader>> = intern_bytecode("compute", &desc.stage)
        .into_iter()
        .collect();
    finalize_pipeline(stages, None, created::PsoRecord::new(false), iid, out_obj)
}

/// `ID3D12Device::CreateComputePipelineStateX` (vtable offset 0x1f0).
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc_ptr: *const ComputeHead,
    _ext_count: u32,
    _ext_ptr: *const u8,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    create_compute(this, desc_ptr, iid, out_obj)
}

struct SubobjectLayout {
    byte_len: usize,
    shader_stage: Option<&'static str>,
}

fn subobject_layout(kind: u32) -> Option<SubobjectLayout> {
    let shader_sub = |stage_name| {
        Some(SubobjectLayout {
            byte_len: 24,
            shader_stage: Some(stage_name),
        })
    };
    let plain = |len| {
        Some(SubobjectLayout {
            byte_len: len,
            shader_stage: None,
        })
    };
    match kind {
        1 => shader_sub("vertex"),
        2 => shader_sub("pixel"),
        3 => shader_sub("domain"),
        4 => shader_sub("hull"),
        5 => shader_sub("geometry"),
        6 => shader_sub("compute"),
        23 => shader_sub("amplification"),
        24 => shader_sub("mesh"),
        0 | 17 => plain(16),
        12 | 19 => plain(24),
        22 => plain(32),
        7 | 15 => plain(40),
        10 => plain(48),
        11 => plain(56),
        21 => plain(64),
        8 => plain(336),
        9 | 13 | 14 | 16 | 18 | 20 => plain(8),
        _ => None,
    }
}

fn checked_subobject_end(offset: usize, sub_len: usize, stream_len: usize) -> Option<usize> {
    let next = offset.checked_add(sub_len)?;
    (next <= stream_len).then_some(next)
}

/// `ID3D12Device2::CreatePipelineState` (pipeline state subobject stream).
pub(crate) extern "system" fn create_stream(
    _: This,
    desc_ptr: *const StreamDesc,
    iid: *const Iid,
    out_obj: *mut This,
) -> HRESULT {
    // SAFETY: title passes StreamDesc pointer; null rejected.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }

    let mut stages = Vec::new();
    let mut gfx_state = host::TitleGraphics::default();
    let mut catalog_rec = created::PsoRecord::new(true);
    let mut cursor = 0usize;

    while desc.size.checked_sub(cursor).is_some_and(|rem| rem >= 8) {
        // SAFETY: verified at least 8 bytes remain in the title's stream buffer.
        let tag = unsafe { desc.stream.add(cursor).cast::<u32>().read_unaligned() };
        let Some(layout) = subobject_layout(tag) else {
            tracing::warn!(
                subobject_tag = tag,
                offset = cursor,
                "encountered unknown pipeline stream subobject; stopping stream parse"
            );
            break;
        };
        let Some(next_cursor) = checked_subobject_end(cursor, layout.byte_len, desc.size) else {
            tracing::warn!(
                subobject_tag = tag,
                offset = cursor,
                subobject_bytes = layout.byte_len,
                stream_bytes = desc.size,
                "truncated pipeline stream subobject; rejecting stream"
            );
            return E_INVALIDARG;
        };

        // SAFETY: verified `[cursor..next_cursor]` lies wholly inside `desc.stream`.
        let sub_ptr = unsafe { desc.stream.add(cursor) };
        if let Some(stage_name) = layout.shader_stage {
            // SAFETY: shader subobject stores D3D12_SHADER_BYTECODE at +8.
            let bc = unsafe { &*sub_ptr.add(8).cast::<Bytecode>() };
            if let Some(interned) = intern_bytecode(stage_name, bc) {
                stages.push(interned);
            }
        }
        // SAFETY: `sub_ptr` points to a complete subobject of `tag` spanning `layout.byte_len` bytes.
        unsafe {
            if gfx_state.read(tag, sub_ptr) {
                catalog_rec.subobject(tag, sub_ptr, layout.byte_len);
            }
        }
        cursor = next_cursor;
    }

    finalize_pipeline(stages, Some(Arc::new(gfx_state)), catalog_rec, iid, out_obj)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const ();
    Table(f)
};

/// Schedules asynchronous catalog persistence via the blob writer thread.
#[inline]
pub(crate) fn schedule_catalog_save() {
    blobs::schedule_catalog_flush();
}

/// Summarizes in-flight PSO compilations for device-removal crash diagnostics.
#[inline]
pub(crate) fn removal_note() -> String {
    blobs::in_flight_summary()
}

/// Installs the stack-dump callback used by the stall detector.
pub fn stacks_at_stall(dump_fn: fn()) {
    crate::stall::stacks_with(dump_fn);
}

/// Configures the on-disk pipeline cache directory.
pub fn use_pipeline_cache(cache_dir: PathBuf) {
    blobs::use_pipeline_cache(cache_dir);
}

/// Registers the title's watchdog heartbeat address for pipeline compilation feeding.
pub fn feed_watchdog_at(heartbeat_addr: usize) {
    make::feed_watchdog_at(heartbeat_addr);
}

/// Returns whether title menu input is held while initial pipelines compile.
#[inline]
pub fn input_held() -> bool {
    make::input_held()
}

/// Blocks the calling title thread until all queued pipelines finish compiling.
#[inline]
pub fn block_until_built() {
    make::block_until_built();
}

/// Performs pre-device pipeline cache environment setup (e.g. `VKD3D_CONFIG` on Wine).
#[inline]
pub(crate) fn set_up_cache_env() {
    blobs::set_up_host_cache();
}

/// Drains pending blob writes and flushes pipeline catalogs at process exit.
#[inline]
pub fn save_pipeline_cache() {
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
        shaders = STAT_LDS_MEETINGS[0].load(Ordering::Relaxed),
        barriers_kept = STAT_LDS_MEETINGS[1].load(Ordering::Relaxed),
        barriers_elided = STAT_LDS_MEETINGS[2].load(Ordering::Relaxed),
        "wave64->2xwave32 LDS synchronization totals"
    );
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn cross_lane_report() {
    let val = |idx: usize| STAT_LANE_READS[idx].load(Ordering::Relaxed);
    tracing::debug!(
        quad_ps_shaders = val(0),
        quad_ps_ops = val(1),
        cs_grad_shaders = val(2),
        cs_grad_ops = val(3),
        cs_bpermute_shaders = val(4),
        cs_bpermute_ops = val(5),
        "cross-lane emulation totals"
    );
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn kill_sites_report() {
    tracing::debug!(
        pixel_shaders = STAT_LIVE_QUADS[0].load(Ordering::Relaxed),
        kill_sites = STAT_LIVE_QUADS[1].load(Ordering::Relaxed),
        "live-quad kill preservation totals"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subobject_bounds_reject_overflow_and_truncation() {
        assert_eq!(checked_subobject_end(0, 8, 8), Some(8));
        assert_eq!(checked_subobject_end(8, 8, 16), Some(16));
        assert_eq!(checked_subobject_end(8, 9, 16), None);
        assert_eq!(checked_subobject_end(usize::MAX, 1, usize::MAX), None);
        assert_eq!(checked_subobject_end(usize::MAX - 3, 8, usize::MAX), None);
    }

    #[test]
    fn skip_hash_parser_filters_invalid_tokens() {
        let parsed = parse_skip_list("0123456789ABCDEF, invalid , fedcba9876543210, 1234");
        assert_eq!(parsed, vec!["0123456789abcdef", "fedcba9876543210"]);
    }
}
