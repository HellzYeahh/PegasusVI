//! On-disk cache for translated host DXIL shaders (`HostShader`).
//!
//! Entries are keyed by a deterministic Blake3 fingerprint incorporating all
//! `pegasus-shader` sources, this codec module, crate version, descriptor-heap
//! bounds, host wave width, float precision mode, shader optimization flags,
//! active `pegasus_shader::SWITCHES`, per-shader override rules, diagnostics
//! sensitivity, and raw console container bytes. Serialized blobs use the
//! length-checked `PSH6` binary wire format stored via `pegasus_pipeline::Cache`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use pegasus_pipeline::{Cache, Converter};
use pegasus_shader::emit::{HostShader, PromotedBinding, PromotedKind, StaticSampler, UserData};
use pegasus_shader::resource::RootIndexedView;
use pegasus_shader::{HwStage, RootType};

use crate::pipeline::pgsp::{self, AbiProfile, PgspPack, ShaderVariant};

const WIRE_MAGIC: [u8; 4] = *b"PSH6";
const WIRE_VERSION: u32 = pegasus_shader::SHADER_CACHE_SCHEMA_VERSION;
const KEY_PREFIX_LEN: usize = 32 + 1 + 1 + 32;
const VEC_RESERVE_CAP: usize = 256;

static SHADER_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static DISK_CACHE: OnceLock<Cache> = OnceLock::new();
static PGSP_PACK: RwLock<Option<Arc<PgspPack>>> = RwLock::new(None);
static HIT_COUNTER: AtomicU64 = AtomicU64::new(0);
static PGSP_HIT_COUNTER: AtomicU64 = AtomicU64::new(0);
static MISS_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Initializes the persistent directory used to store translated host shaders
/// and memory-maps any valid `PGSP01` dual-heap pack (`shaders.pgsp`) present.
pub fn use_shader_cache(path: PathBuf) {
    let _ = SHADER_CACHE_DIR.set(path.clone());
    match Cache::open(path) {
        Ok(cache) => {
            let _ = DISK_CACHE.set(cache);
        }
        Err(reason) => {
            tracing::warn!(
                %reason,
                "shader cache open failed; translating shaders without disk caching"
            );
        }
    }
    reload_pgsp_pack();
}

/// Returns the configured shader cache directory, if initialized.
pub(crate) fn cache_dir() -> Option<&'static PathBuf> {
    SHADER_CACHE_DIR.get()
}

/// Releases any active memory-mapped `PGSP01` handle (required on Windows before
/// atomically replacing `shaders.pgsp` during `Prepare Game`).
pub(crate) fn unload_pgsp_pack() {
    let mut guard = PGSP_PACK.write().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

/// Opens (or reloads) the `PGSP01` packfile in the configured shader cache directory.
/// Missing or corrupt packs fail closed to `None` so runtime seamlessly falls back
/// to loose `PSH4` disk files and live `Compiler 4.0` translation.
pub(crate) fn reload_pgsp_pack() -> bool {
    let Some(dir) = SHADER_CACHE_DIR.get() else {
        return false;
    };
    let pack_path = pgsp::default_pack_path(dir);
    let loaded = match PgspPack::open(&pack_path) {
        Ok(pack) => {
            tracing::info!(
                path = %pack_path.display(),
                sections = pack.sections().len(),
                bytes = pack.file_bytes(),
                "PGSP01 memory-mapped shader pack loaded"
            );
            Some(Arc::new(pack))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            tracing::warn!(
                path = %pack_path.display(),
                %err,
                "PGSP01 shader pack invalid; falling back to loose PSH4 cache"
            );
            None
        }
    };
    let ok = loaded.is_some();
    let mut guard = PGSP_PACK.write().unwrap_or_else(|e| e.into_inner());
    *guard = loaded;
    ok
}

/// Returns a cloned handle to the currently loaded `PGSP01` pack, if any.
pub(crate) fn active_pgsp_pack() -> Option<Arc<PgspPack>> {
    PGSP_PACK
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(Arc::clone)
}

/// Returns `(hits, misses)` recorded by the shader disk cache since startup
/// (including L1 `PGSP01` mmap hits).
pub(crate) fn counts() -> (u64, u64) {
    (
        HIT_COUNTER.load(Ordering::Relaxed),
        MISS_COUNTER.load(Ordering::Relaxed),
    )
}

/// Returns total L1 `PGSP01` memory-mapped shader cache hits since startup.
#[allow(dead_code)]
pub(crate) fn pgsp_hits() -> u64 {
    PGSP_HIT_COUNTER.load(Ordering::Relaxed)
}

/// Returns the active 32-byte deterministic translator fingerprint used to key
/// both loose `PSH4` entries and `PGSP01` ABI sections.
pub(crate) fn translator_hash() -> [u8; 32] {
    *static_translator_hash()
}

/// Serializes `shader` into `PSH4` wire bytes for `PGSP01` packing.
pub(crate) fn encode_wire_bytes(shader: &HostShader) -> Vec<u8> {
    encode_wire(shader)
}

/// Decodes `PSH4` wire bytes back into a [`HostShader`].
#[cfg(test)]
pub(crate) fn decode_wire_bytes(blob: &[u8]) -> Option<HostShader> {
    decode_wire(blob)
}

/// Translates a console shader container via the promoted ABI, using the disk cache when enabled.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    fetch_or_emit(container, "shader.dxil", |bytes| {
        pegasus_shader::emit::translate(bytes).map_err(|e| e.to_string())
    })
}

/// Translates a console shader container on the baseline (`space0`/`space1`) ABI
/// without `space2` promotion, stored under its own converter namespace.
pub(crate) fn host_shader_baseline(container: &[u8]) -> Result<HostShader, String> {
    fetch_or_emit(container, "shader-baseline.dxil", |bytes| {
        pegasus_shader::emit::translate_baseline(bytes).map_err(|e| e.to_string())
    })
}

/// Translates the quad-sample-masked pixel shader variant under a dedicated cache namespace.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    fetch_or_emit(container, "shader-quad-mask.dxil", |bytes| {
        pegasus_shader::emit::translate_quad_masked(bytes).map_err(|e| e.to_string())
    })
}

/// Translates a mesh-paired pixel shader variant with NVIDIA `USER_ZERO` root-CBV scoping.
pub(crate) fn host_shader_mesh_pixel(container: &[u8]) -> Result<HostShader, String> {
    fetch_or_emit(container, "shader-mesh-ps.dxil", |bytes| {
        pegasus_shader::emit::translate_mesh_pixel(bytes).map_err(|e| e.to_string())
    })
}

/// Translates a mesh-paired pixel shader baseline (`space0`/`space1`) variant.
pub(crate) fn host_shader_mesh_pixel_baseline(container: &[u8]) -> Result<HostShader, String> {
    fetch_or_emit(container, "shader-mesh-ps-baseline.dxil", |bytes| {
        pegasus_shader::emit::translate_mesh_pixel_baseline(bytes).map_err(|e| e.to_string())
    })
}

/// Translates a mesh-paired quad-sample-masked pixel shader variant.
pub(crate) fn host_shader_mesh_pixel_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    fetch_or_emit(container, "shader-mesh-ps-quad.dxil", |bytes| {
        pegasus_shader::emit::translate_mesh_pixel_quad_masked(bytes).map_err(|e| e.to_string())
    })
}

fn static_translator_hash() -> &'static [u8; 32] {
    static FINGERPRINT: OnceLock<[u8; 32]> = OnceLock::new();
    FINGERPRINT.get_or_init(|| {
        let loop_cap = pegasus_shader::emit::loop_limit();
        if loop_cap != pegasus_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                loop_cap,
                "PEGASUS_SHADER_LOOP_LIMIT active for shader translation"
            );
        }

        // Probe host descriptor-heap bounds before freezing the cache key digest.
        crate::descriptor::host::probe_view_limit();

        let mut hasher = blake3::Hasher::new();
        let all_sources = pegasus_shader::sources()
            .iter()
            .copied()
            .chain([include_str!("shader_cache.rs")]);
        for text in all_sources {
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }

        hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
        hasher.update(&loop_cap.to_le_bytes());
        hasher.update(&pegasus_shader::emit::view_heap_limit().to_le_bytes());
        hasher.update(&pegasus_shader::emit::view_title_limit().to_le_bytes());
        // Empty and absent environment values share the raw switch encoding.
        // Their resolved C6 modes differ, including for PGSP section selection.
        hasher.update(&[u8::from(pegasus_shader::emit::c6_tables_enabled())]);
        hasher.update(&[
            u8::from(pegasus_shader::emit::host_uses_wave32()),
            u8::from(pegasus_shader::emit::host_is_nvidia()),
            pegasus_shader::emit::nv_mesh_ps_cbv_mode_tag(),
            u8::from(pegasus_shader::emit::amd_rdna2_safe()),
            u8::from(pegasus_shader::emit::radv_anim_cache()),
        ]);
        if pegasus_shader::emit::host_needs_wave32_pin() {
            hasher.update(&pegasus_shader::emit::host_min_wave().to_le_bytes());
        }
        hasher.update(&pegasus_shader::emit::host_float_bits().to_le_bytes());
        hasher.update(&pegasus_shader::emit::shader_opt().to_le_bytes());

        for switch_name in pegasus_shader::SWITCHES {
            hasher.update(switch_name.as_bytes());
            hasher.update(b"=");
            if let Some(val) = pegasus_core::env::var_os(switch_name) {
                hasher.update(val.as_encoded_bytes());
            }
            hasher.update(&[0u8]);
        }

        *hasher.finalize().as_bytes()
    })
}

fn assemble_cache_key(container: &[u8]) -> Vec<u8> {
    let base_hash = static_translator_hash();
    let wave32 = u8::from(pegasus_shader::emit::host_uses_wave32());
    let diag_sensitive = u8::from(pegasus_shader::emit::differs_by_diagnostics(container));
    let rule_hash = pegasus_shader::emit::rules_for(container);

    let mut key = Vec::with_capacity(KEY_PREFIX_LEN + container.len());
    key.extend_from_slice(base_hash);
    key.push(wave32);
    key.push(diag_sensitive);
    key.extend_from_slice(&rule_hash);
    key.extend_from_slice(container);
    debug_assert_eq!(key.len(), KEY_PREFIX_LEN + container.len());
    key
}

/// A baseline or masked namespace must contain actual baseline DXIL.
/// Clearing reflection cannot repair bytecode that still references space2.
fn decode_variant(blob: &[u8], variant: ShaderVariant) -> Option<HostShader> {
    let shader = decode_wire(blob)?;
    (shader.promoted.is_empty()
        || matches!(variant, ShaderVariant::Promoted | ShaderVariant::MeshPixel))
    .then_some(shader)
}

fn lookup_pgsp_pack(
    pack: &PgspPack,
    container: &[u8],
    variant: ShaderVariant,
    translator_hash: &[u8; 32],
    profile: AbiProfile,
) -> Option<HostShader> {
    let sec_idx = pack.find_section(translator_hash, Some(profile))?;
    let source_blake3 = *blake3::hash(container).as_bytes();
    let rule_hash = pegasus_shader::emit::rules_for(container);
    let diag_sensitive = pegasus_shader::emit::differs_by_diagnostics(container);
    pack.lookup_with(
        sec_idx,
        &source_blake3,
        variant,
        &rule_hash,
        diag_sensitive,
        |bytes| decode_variant(bytes, variant),
    )
}

fn fetch_or_emit<F>(
    container: &[u8],
    namespace: &'static str,
    translate: F,
) -> Result<HostShader, String>
where
    F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
{
    // L1: Zero-syscall `PGSP01` memory-mapped dual-heap shader pack.
    let pgsp_pack = active_pgsp_pack();
    let pgsp_present = pgsp_pack.is_some();
    if let Some(variant) = ShaderVariant::from_namespace(namespace)
        && let Some(pack) = pgsp_pack
    {
        let _zone = pegasus_tracy::zone!("shader_cache::pgsp_lookup");
        let base_hash = static_translator_hash();
        let profile = AbiProfile::detect_active();
        if let Some(shader) = lookup_pgsp_pack(&pack, container, variant, base_hash, profile) {
            HIT_COUNTER.fetch_add(1, Ordering::Relaxed);
            PGSP_HIT_COUNTER.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
    }

    // L2: Loose `PSH4` on-disk cache (fallback when pack absent/outdated or post-pack hotfix).
    let Some(cache) = DISK_CACHE.get() else {
        let _inq_span = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::ShaderTranslate,
            namespace,
            container.len() as u64,
        );
        let t0 = pegasus_core::inquisitor::is_enabled().then(std::time::Instant::now);
        let res = translate(container);
        if let (Some(start), Ok(sh)) = (t0, &res) {
            let ms = start.elapsed().as_secs_f32() * 1000.0;
            crate::inquisitor_bridge::record_shader_miss_runtime(
                container,
                crate::inquisitor_bridge::hw_stage_token(sh.stage),
                namespace,
                pgsp_present,
                false,
                ms,
                crate::pipeline::blobs::current_thread_label(),
            );
        }
        return res;
    };

    let key_blob = assemble_cache_key(container);
    let bridge = TranslateConverter {
        namespace,
        translate,
        ran_emit: AtomicBool::new(false),
        emit_us: AtomicU64::new(0),
    };

    for _ in 0..2 {
        let artifact_path = cache
            .get_or_convert(&bridge, &key_blob)
            .map_err(|err| format!("{err:#}"))?;
        let parsed = {
            let _zone = pegasus_tracy::zone!("shader_cache::read");
            std::fs::read(&artifact_path)
                .ok()
                .and_then(|raw| decode_variant(&raw, ShaderVariant::from_namespace(namespace)?))
        };
        if let Some(shader) = parsed {
            if bridge.ran_emit.load(Ordering::Relaxed) {
                MISS_COUNTER.fetch_add(1, Ordering::Relaxed);
                if pegasus_core::inquisitor::is_enabled() {
                    let ms = bridge.emit_us.load(Ordering::Relaxed) as f32 / 1000.0;
                    crate::inquisitor_bridge::record_shader_miss_runtime(
                        container,
                        crate::inquisitor_bridge::hw_stage_token(shader.stage),
                        namespace,
                        pgsp_present,
                        true,
                        ms,
                        crate::pipeline::blobs::current_thread_label(),
                    );
                }
                tracing::trace!(entry = %artifact_path.display(), "shader cache miss populated");
            } else {
                HIT_COUNTER.fetch_add(1, Ordering::Relaxed);
                tracing::trace!(entry = %artifact_path.display(), "shader cache hit loaded");
            }
            return Ok(shader);
        }
        tracing::debug!(
            entry = %artifact_path.display(),
            "discarding corrupt shader cache artifact and regenerating"
        );
        let _ = std::fs::remove_file(&artifact_path);
    }

    MISS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let _inq_span = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::ShaderTranslate,
        namespace,
        container.len() as u64,
    );
    let t0 = pegasus_core::inquisitor::is_enabled().then(std::time::Instant::now);
    let res = (bridge.translate)(container);
    if let (Some(start), Ok(sh)) = (t0, &res) {
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        crate::inquisitor_bridge::record_shader_miss_runtime(
            container,
            crate::inquisitor_bridge::hw_stage_token(sh.stage),
            namespace,
            pgsp_present,
            true,
            ms,
            crate::pipeline::blobs::current_thread_label(),
        );
    }
    res
}

struct TranslateConverter<F> {
    namespace: &'static str,
    translate: F,
    ran_emit: AtomicBool,
    emit_us: AtomicU64,
}

impl<F> Converter for TranslateConverter<F>
where
    F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
{
    fn id(&self) -> &'static str {
        self.namespace
    }

    fn version(&self) -> u32 {
        WIRE_VERSION
    }

    fn convert(&self, keyed_input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran_emit.store(true, Ordering::Relaxed);
        let _inq_span = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::ShaderTranslate,
            self.namespace,
            keyed_input.len() as u64,
        );
        let t0 = pegasus_core::inquisitor::is_enabled().then(std::time::Instant::now);
        let shader =
            (self.translate)(&keyed_input[KEY_PREFIX_LEN..]).map_err(anyhow::Error::msg)?;
        if let Some(start) = t0 {
            self.emit_us.store(
                start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64,
                Ordering::Relaxed,
            );
        }
        let _zone = pegasus_tracy::zone!("shader_cache::encode");
        Ok(encode_wire(&shader))
    }
}

fn stage_to_wire(stage: HwStage) -> u32 {
    match stage {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Ms => 6,
        HwStage::Cs => 7,
    }
}

fn wire_to_stage(tag: u32) -> Option<HwStage> {
    Some(match tag {
        0 => HwStage::Ls,
        1 => HwStage::Hs,
        2 => HwStage::Es,
        3 => HwStage::Gs,
        4 => HwStage::Vs,
        5 => HwStage::Ps,
        6 => HwStage::Ms,
        7 => HwStage::Cs,
        _ => return None,
    })
}

const KNOWN_ROOT_KINDS: [RootType; 6] = [
    RootType::Constants,
    RootType::Descriptor,
    RootType::Table,
    RootType::ImmediateSampler,
    RootType::ResourceHeap,
    RootType::SamplerHeap,
];

fn root_to_wire(kind: RootType) -> u32 {
    if let RootType::Other(extra) = kind {
        return (KNOWN_ROOT_KINDS.len() as u32).saturating_add(extra);
    }
    KNOWN_ROOT_KINDS
        .iter()
        .position(|&candidate| candidate == kind)
        .unwrap_or(0) as u32
}

fn wire_to_root(code: u32) -> RootType {
    KNOWN_ROOT_KINDS
        .get(code as usize)
        .copied()
        .unwrap_or_else(|| RootType::Other(code - KNOWN_ROOT_KINDS.len() as u32))
}

struct WireEncoder {
    out: Vec<u8>,
}

impl WireEncoder {
    fn with_magic(magic: [u8; 4]) -> Self {
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(&magic);
        Self { out }
    }

    fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    fn byte_vec(&mut self, slice: &[u8]) {
        self.u32(slice.len() as u32);
        self.out.extend_from_slice(slice);
    }

    fn into_bytes(self) -> Vec<u8> {
        self.out
    }
}

struct WireDecoder<'a> {
    rest: &'a [u8],
}

impl<'a> WireDecoder<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { rest: input }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.rest.split_at_checked(n)?;
        self.rest = tail;
        Some(head)
    }

    fn u32(&mut self) -> Option<u32> {
        let raw: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(raw))
    }

    fn u8_word(&mut self) -> Option<u8> {
        u8::try_from(self.u32()?).ok()
    }

    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }

    fn byte_vec(&mut self) -> Option<Vec<u8>> {
        let len = self.u32()? as usize;
        Some(self.take(len)?.to_vec())
    }

    fn decode_list<T>(
        &mut self,
        mut read_one: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<Vec<T>> {
        let count = self.u32()? as usize;
        let mut items = Vec::with_capacity(count.min(VEC_RESERVE_CAP));
        for _ in 0..count {
            items.push(read_one(self)?);
        }
        Some(items)
    }

    fn at_eof(&self) -> bool {
        self.rest.is_empty()
    }
}

fn encode_wire(shader: &HostShader) -> Vec<u8> {
    let mut enc = WireEncoder::with_magic(WIRE_MAGIC);
    enc.u32(stage_to_wire(shader.stage));
    enc.byte_vec(&shader.dxil);

    enc.u32(shader.user_data.len() as u32);
    for ud in &shader.user_data {
        enc.u32(ud.index);
        enc.u32(u32::from(ud.slot));
        enc.u32(root_to_wire(ud.root));
        enc.u32(ud.dword);
    }

    enc.u32(shader.samplers.len() as u32);
    for words in &shader.samplers {
        for &w in words {
            enc.u32(w);
        }
    }

    enc.u32(shader.static_samplers.len() as u32);
    for s in &shader.static_samplers {
        enc.u32(s.filter);
        enc.u32(s.address[0]);
        enc.u32(s.address[1]);
        enc.u32(s.address[2]);
        enc.f32(s.mip_lod_bias);
        enc.u32(s.max_anisotropy);
        enc.u32(s.comparison);
        enc.u32(s.border);
        enc.f32(s.min_lod);
        enc.f32(s.max_lod);
    }

    enc.byte_vec(&shader.root_cbvs);
    enc.byte_vec(&shader.root_srvs);
    enc.byte_vec(&shader.root_uavs);

    enc.u32(shader.root_indexed_views.len() as u32);
    for v in &shader.root_indexed_views {
        enc.u32(u32::from(v.table_slot));
        enc.u32(u32::from(v.constant_slot));
        enc.u32(v.constant_dword);
        enc.u32(v.byte_offset);
        enc.u32(u32::from(v.shift));
    }

    enc.u32(shader.half_views.len() as u32);
    for &(slot, dword) in &shader.half_views {
        enc.u32(u32::from(slot));
        enc.u32(dword);
    }
    enc.u32(shader.half_accesses);
    enc.u32(shader.lds_meetings[0]);
    enc.u32(shader.lds_meetings[1]);

    enc.u32(shader.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &shader.constant_reads {
        enc.u32(u32::from(slot));
        enc.u32(dword);
        enc.u32(end);
        enc.u32(computed);
    }

    enc.u32(shader.slot_views.len() as u32);
    for &(slot, entry) in &shader.slot_views {
        enc.u32(u32::from(slot));
        enc.u32(entry);
    }

    enc.u32(shader.promoted.len() as u32);
    for p in &shader.promoted {
        enc.u32(u32::from(p.table_slot));
        enc.u32(p.table_dword);
        enc.u32(p.kind as u32);
        enc.u32(p.register);
        enc.u32(p.dxil_shape);
        enc.u32(p.comp_ty);
        enc.u32(p.cbv_bytes);
    }
    enc.u32(u32::from(shader.writes_resource_heap));
    enc.u32(u32::from(shader.uses_heap_rtas));

    enc.into_bytes()
}

fn decode_wire(blob: &[u8]) -> Option<HostShader> {
    let mut dec = WireDecoder::new(blob);
    if dec.take(4)? != WIRE_MAGIC {
        return None;
    }

    let hw_stage = wire_to_stage(dec.u32()?)?;
    let dxil_bytes = dec.byte_vec()?;
    let ud_entries = dec.decode_list(|d| {
        Some(UserData {
            index: d.u32()?,
            slot: d.u8_word()?,
            root: wire_to_root(d.u32()?),
            dword: d.u32()?,
        })
    })?;
    let raw_samplers = dec.decode_list(|d| Some([d.u32()?, d.u32()?, d.u32()?, d.u32()?]))?;
    let statics = dec.decode_list(|d| {
        Some(StaticSampler {
            filter: d.u32()?,
            address: [d.u32()?, d.u32()?, d.u32()?],
            mip_lod_bias: d.f32()?,
            max_anisotropy: d.u32()?,
            comparison: d.u32()?,
            border: d.u32()?,
            min_lod: d.f32()?,
            max_lod: d.f32()?,
        })
    })?;

    let cbvs = dec.byte_vec()?;
    let srvs = dec.byte_vec()?;
    let uavs = dec.byte_vec()?;

    let indexed_views = dec.decode_list(|d| {
        let table_slot = d.u8_word()?;
        let constant_slot = d.u8_word()?;
        let constant_dword = d.u32()?;
        let byte_offset = d.u32()?;
        let shift = d.u8_word().filter(|&s| s < 32)?;
        Some(RootIndexedView {
            table_slot,
            constant_slot,
            constant_dword,
            byte_offset,
            shift,
        })
    })?;

    let half_list = dec.decode_list(|d| Some((d.u8_word()?, d.u32()?)))?;
    let half_hits = dec.u32()?;
    let lds_pair = [dec.u32()?, dec.u32()?];
    let const_list = dec.decode_list(|d| Some((d.u8_word()?, d.u32()?, d.u32()?, d.u32()?)))?;
    let slot_list = dec.decode_list(|d| Some((d.u8_word()?, d.u32()?)))?;

    let promo_list = dec.decode_list(|d| {
        let table_slot = d.u8_word()?;
        let table_dword = d.u32()?;
        if table_dword % 8 != 0 {
            return None;
        }
        let kind = match d.u32()? {
            0 => PromotedKind::Cbv,
            1 => PromotedKind::Srv,
            2 => PromotedKind::Uav,
            3 => PromotedKind::RawCbvSrv,
            _ => return None,
        };
        Some(PromotedBinding {
            table_slot,
            table_dword,
            kind,
            register: d.u32()?,
            dxil_shape: d.u32()?,
            comp_ty: d.u32()?,
            cbv_bytes: d.u32()?,
        })
    })?;

    let heap_writes = match dec.u32()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let heap_rtas = match dec.u32()? {
        0 => false,
        1 => true,
        _ => return None,
    };

    if !dec.at_eof() {
        return None;
    }

    let shader = HostShader {
        stage: hw_stage,
        dxil: dxil_bytes,
        user_data: ud_entries,
        samplers: raw_samplers,
        static_samplers: statics,
        root_cbvs: cbvs,
        root_srvs: srvs,
        root_uavs: uavs,
        root_indexed_views: indexed_views,
        half_views: half_list,
        half_accesses: half_hits,
        lds_meetings: lds_pair,
        constant_reads: const_list,
        slot_views: slot_list,
        promoted: promo_list,
        writes_resource_heap: heap_writes,
        uses_heap_rtas: heap_rtas,
    };
    shader.valid_promotions().then_some(shader)
}

// Codec roundtrip and corruption rejection checks.
#[cfg(test)]
mod unit_tests {
    use super::{
        HostShader, HwStage, PromotedBinding, PromotedKind, RootIndexedView, RootType,
        StaticSampler, UserData, decode_wire, encode_wire,
    };

    fn build_fixture() -> HostShader {
        let compute_stage = HwStage::Cs;
        let table_root = RootType::Table;
        HostShader {
            stage: compute_stage,
            dxil: vec![0x44, 0x58, 0x42, 0x43, 1, 2, 3, 4],
            user_data: vec![
                UserData {
                    index: 0,
                    slot: 2,
                    root: table_root,
                    dword: 0,
                },
                UserData {
                    index: 5,
                    slot: 1,
                    root: RootType::Other(9),
                    dword: 16,
                },
            ],
            samplers: vec![[0x11, 0x22, 0x33, 0x44]],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 2, 3],
                mip_lod_bias: -0.25,
                max_anisotropy: 8,
                comparison: 4,
                border: 2,
                min_lod: 0.0,
                max_lod: 12.0,
            }],
            root_cbvs: vec![0, 3],
            root_srvs: vec![1, 4],
            root_uavs: vec![2],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 3,
                constant_slot: 0,
                constant_dword: 7,
                byte_offset: 64,
                shift: 5,
            }],
            half_views: vec![(3, 8)],
            half_accesses: 11,
            lds_meetings: [4, 2],
            constant_reads: vec![(1, 0, 128, 3)],
            slot_views: vec![(2, 19)],
            promoted: vec![
                PromotedBinding {
                    table_slot: 2,
                    table_dword: 16,
                    kind: PromotedKind::Cbv,
                    register: 0,
                    dxil_shape: 13,
                    comp_ty: 256,
                    cbv_bytes: 256,
                },
                PromotedBinding {
                    table_slot: 2,
                    table_dword: 24,
                    kind: PromotedKind::Srv,
                    register: 1,
                    dxil_shape: 2,
                    comp_ty: 0x409,
                    cbv_bytes: 0,
                },
                PromotedBinding {
                    table_slot: 2,
                    table_dword: 32,
                    kind: PromotedKind::RawCbvSrv,
                    register: 0,
                    dxil_shape: 11,
                    comp_ty: 0,
                    cbv_bytes: 128,
                },
            ],
            writes_resource_heap: true,
            uses_heap_rtas: true,
        }
    }

    #[test]
    fn d47_space2_cache_rejects_invalid_extents_shapes_and_dynamic_aliases() {
        let mut src = build_fixture();
        let original = src.promoted.clone();
        for bad in [
            PromotedBinding {
                cbv_bytes: 0,
                comp_ty: 0,
                ..original[0]
            },
            PromotedBinding {
                cbv_bytes: 65552,
                comp_ty: 65552,
                ..original[0]
            },
            PromotedBinding {
                comp_ty: 16,
                ..original[0]
            },
            PromotedBinding {
                dxil_shape: 3,
                ..original[1]
            },
            PromotedBinding {
                register: u32::MAX,
                ..original[1]
            },
            PromotedBinding {
                table_slot: 3,
                ..original[1]
            },
        ] {
            src.promoted = vec![bad];
            assert!(decode_wire(&encode_wire(&src)).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn wire_codec_roundtrips_and_rejects_malformed_blobs() {
        assert_eq!(super::WIRE_MAGIC, *b"PSH6");
        assert_eq!(super::WIRE_VERSION, 6);
        let src = build_fixture();
        let raw = encode_wire(&src);
        assert_eq!(&raw[..4], b"PSH6");
        let parsed = decode_wire(&raw).expect("valid PSH6 payload decodes");

        // Stale v3.7.0 `PSH5` wire bytes must be rejected cleanly.
        let mut stale_psh5 = raw.clone();
        stale_psh5[..4].copy_from_slice(b"PSH5");
        assert!(
            decode_wire(&stale_psh5).is_none(),
            "stale v3.7.0 PSH5 bytes must fail PSH6 decode_wire cleanly"
        );

        assert_eq!(parsed.stage, src.stage);
        assert_eq!(parsed.dxil, src.dxil);
        assert_eq!(parsed.user_data.len(), src.user_data.len());
        assert_eq!(parsed.user_data[1].root, RootType::Other(9));
        assert_eq!(parsed.samplers, src.samplers);
        assert_eq!(parsed.static_samplers.len(), 1);
        assert_eq!(parsed.static_samplers[0].mip_lod_bias, -0.25);
        assert_eq!(parsed.root_cbvs, src.root_cbvs);
        assert_eq!(parsed.root_srvs, src.root_srvs);
        assert_eq!(parsed.root_uavs, src.root_uavs);
        assert_eq!(parsed.root_indexed_views.len(), 1);
        assert_eq!(parsed.root_indexed_views[0].shift, 5);
        assert_eq!(parsed.half_views, src.half_views);
        assert_eq!(parsed.half_accesses, src.half_accesses);
        assert_eq!(parsed.lds_meetings, src.lds_meetings);
        assert_eq!(parsed.constant_reads, src.constant_reads);
        assert_eq!(parsed.slot_views, src.slot_views);
        assert_eq!(parsed.promoted, src.promoted);
        assert_eq!(parsed.writes_resource_heap, src.writes_resource_heap);
        assert_eq!(parsed.uses_heap_rtas, src.uses_heap_rtas);

        let mut unaligned = src.clone();
        unaligned.promoted[0].table_dword = 4;
        assert!(decode_wire(&encode_wire(&unaligned)).is_none());

        let mut wrong_magic = raw.clone();
        wrong_magic[0] ^= 0xff;
        assert!(decode_wire(&wrong_magic).is_none());

        assert!(decode_wire(&raw[..raw.len() - 1]).is_none());

        let mut extra = raw;
        extra.push(0xaa);
        assert!(decode_wire(&extra).is_none());
    }

    #[test]
    fn pgsp_l1_lookup_hits_matching_abi_and_invalidates_on_translator_hash_change() {
        use super::{AbiProfile, ShaderVariant, lookup_pgsp_pack};
        use crate::pipeline::pgsp::{PackEntryInput, PgspBuilder, SectionKey, hw_stage_wire_byte};

        let shader = build_fixture();
        let container = b"synthetic-console-dxbc-container-for-pgsp-l1";
        let hash_active = [0x42u8; 32];
        let hash_stale = [0x99u8; 32];

        let mut builder = PgspBuilder::new([0x11u8; 32]);
        let key = SectionKey {
            profile: AbiProfile::NvW32_1M,
            view_heap_limit: AbiProfile::NvW32_1M.view_heap_clamp(),
            view_title_limit: AbiProfile::NvW32_1M.view_title_limit(),
            abi_flags: 1,
            translator_hash: hash_active,
        };
        let sec = builder.add_section(key).unwrap();
        // The section and hash can match while the payload has the wrong root ABI.
        for variant in [ShaderVariant::Promoted, ShaderVariant::Baseline] {
            builder.push_entry(
                sec,
                PackEntryInput {
                    source_blake3: *blake3::hash(container).as_bytes(),
                    variant,
                    hw_stage: hw_stage_wire_byte(shader.stage),
                    rule_hash: pegasus_shader::emit::rules_for(container),
                    diag_sensitive: pegasus_shader::emit::differs_by_diagnostics(container),
                    has_bvh_auto: false,
                    has_lds_fix: true,
                    psh4_wire: encode_wire(&shader),
                },
            );
        }
        let (bytes, _) = builder.finish_to_vec().unwrap();
        let pack = crate::pipeline::pgsp::PgspPack::from_bytes(bytes).unwrap();

        let hit = lookup_pgsp_pack(
            &pack,
            container,
            ShaderVariant::Promoted,
            &hash_active,
            AbiProfile::NvW32_1M,
        )
        .expect("matching translator_hash + profile hits PGSP01 L1");
        assert_eq!(hit.dxil, shader.dxil);
        assert_eq!(hit.promoted, shader.promoted);
        assert!(
            lookup_pgsp_pack(
                &pack,
                container,
                ShaderVariant::Baseline,
                &hash_active,
                AbiProfile::NvW32_1M,
            )
            .is_none(),
            "promoted DXIL must never populate the paired baseline"
        );

        // Changed translator hash or mismatched dual-heap profile must miss (triggering L2/L3 fallback).
        assert!(
            lookup_pgsp_pack(
                &pack,
                container,
                ShaderVariant::Promoted,
                &hash_stale,
                AbiProfile::NvW32_1M,
            )
            .is_none()
        );
        assert!(
            lookup_pgsp_pack(
                &pack,
                container,
                ShaderVariant::Promoted,
                &hash_active,
                AbiProfile::AmdW64_2M,
            )
            .is_none()
        );
    }
}
