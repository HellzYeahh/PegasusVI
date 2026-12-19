//! Persistent on-disk cache for translated host DXIL shaders (`HostShader`).
//!
//! Each cache lookup is keyed by a deterministic fingerprint of the translator sources,
//! binary codec source, crate version, descriptor-heap clamps, host wave width, float
//! precision mode, optimization flags, active `pegasus_shader::SWITCHES`, per-program
//! override rules, diagnostics divergence bit, and raw console container bytes.
//! Serialization uses a compact length-checked binary framing (`PSH3`) backed by
//! `pegasus_pipeline::Cache`.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use pegasus_pipeline::{Cache, Converter};
use pegasus_shader::emit::{HostShader, PromotedBinding, PromotedKind, StaticSampler, UserData};
use pegasus_shader::resource::RootIndexedView;
use pegasus_shader::{HwStage, RootType};

const CODEC_MAGIC: [u8; 4] = *b"PSH4";
const CONVERTER_VERSION: u32 = 4;
const KEY_HEADER_BYTES: usize = 32 + 1 + 1 + 32;
const MAX_PREALLOC_ITEMS: usize = 256;

const STAGE_TABLE: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

static SHADER_STORE: OnceLock<Cache> = OnceLock::new();
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Configures the directory where translated `HostShader` entries are stored.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(store) => {
            let _ = SHADER_STORE.set(store);
        }
        Err(err) => {
            tracing::warn!(
                reason = %err,
                "shader cache open failed; translating shaders without disk caching"
            );
        }
    }
}

/// Returns cumulative `(cache_hits, cache_misses)` recorded since startup.
pub(crate) fn counts() -> (u64, u64) {
    (
        CACHE_HITS.load(Ordering::Relaxed),
        CACHE_MISSES.load(Ordering::Relaxed),
    )
}

/// Translates a console shader container, reading from or populating the disk cache if enabled.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    lookup_or_translate(container, "shader.dxil", |raw| {
        pegasus_shader::emit::translate(raw).map_err(|err| err.to_string())
    })
}

/// Translates a console shader container on the baseline (`space0`/`space1`) ABI
/// with `space2` promotion disabled, cached independently from promoted entries.
pub(crate) fn host_shader_baseline(container: &[u8]) -> Result<HostShader, String> {
    lookup_or_translate(container, "shader-baseline.dxil", |raw| {
        pegasus_shader::emit::translate_baseline(raw).map_err(|err| err.to_string())
    })
}

/// Translates the quad-sample-masked pixel shader variant, cached independently from the base shader.
pub(crate) fn host_shader_quad_masked(raw_container: &[u8]) -> Result<HostShader, String> {
    lookup_or_translate(raw_container, "shader-quad-mask.dxil", |raw| {
        pegasus_shader::emit::translate_quad_masked(raw).map_err(|err| err.to_string())
    })
}

fn translator_fingerprint() -> &'static [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let loop_cap = pegasus_shader::emit::loop_limit();
        if loop_cap != pegasus_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                loop_cap,
                "PEGASUS_SHADER_LOOP_LIMIT active for shader translation"
            );
        }

        // Ensure host descriptor heap bounds are probed before freezing the cache key.
        crate::descriptor::host::probe_view_limit();

        let mut digest = blake3::Hasher::default();
        for src in pegasus_shader::sources()
            .iter()
            .copied()
            .chain(std::iter::once(include_str!("shader_cache.rs")))
        {
            digest.update(&(src.len() as u64).to_le_bytes());
            digest.update(src.as_bytes());
        }

        digest.update(env!("CARGO_PKG_VERSION").as_bytes());
        digest.update(&loop_cap.to_le_bytes());
        digest.update(&pegasus_shader::emit::view_heap_limit().to_le_bytes());
        digest.update(&pegasus_shader::emit::view_title_limit().to_le_bytes());
        digest.update(&[u8::from(pegasus_shader::emit::host_uses_wave32())]);
        digest.update(&pegasus_shader::emit::host_float_bits().to_le_bytes());
        digest.update(&pegasus_shader::emit::shader_opt().to_le_bytes());

        for env_key in pegasus_shader::SWITCHES {
            digest.update(env_key.as_bytes());
            digest.update(b"=");
            if let Some(val) = pegasus_core::env::var_os(env_key) {
                digest.update(val.as_encoded_bytes());
            }
            digest.update(&[0u8]);
        }

        *digest.finalize().as_bytes()
    })
}

fn lookup_or_translate<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync>(
    container: &[u8],
    converter_id: &'static str,
    emit_fn: F,
) -> Result<HostShader, String> {
    let Some(store) = SHADER_STORE.get() else {
        return emit_fn(container);
    };

    let fingerprint = translator_fingerprint();
    let wave32_flag = u8::from(pegasus_shader::emit::host_uses_wave32());
    let diag_flag = u8::from(pegasus_shader::emit::differs_by_diagnostics(container));
    let rules_digest = pegasus_shader::emit::rules_for(container);

    let mut payload = Vec::with_capacity(KEY_HEADER_BYTES + container.len());
    payload.extend_from_slice(fingerprint);
    payload.push(wave32_flag);
    payload.push(diag_flag);
    payload.extend_from_slice(&rules_digest);
    payload.extend_from_slice(container);
    debug_assert_eq!(payload.len(), KEY_HEADER_BYTES + container.len());

    let adapter = ShaderConverter {
        converter_id,
        emit_fn,
        invoked: AtomicBool::new(false),
    };

    for _attempt in 0..2 {
        let entry_path = store
            .get_or_convert(&adapter, &payload)
            .map_err(|err| format!("{err:#}"))?;
        let decoded = {
            let _tracy = pegasus_tracy::zone!("shader_cache::read");
            std::fs::read(&entry_path)
                .ok()
                .and_then(|raw| decode_host_shader(&raw))
        };
        if let Some(shader) = decoded {
            if adapter.invoked.load(Ordering::Relaxed) {
                CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
                tracing::trace!(entry = %entry_path.display(), "shader cache miss populated");
            } else {
                CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                tracing::trace!(entry = %entry_path.display(), "shader cache hit loaded");
            }
            return Ok(shader);
        }
        tracing::debug!(
            entry = %entry_path.display(),
            "discarding unreadable shader cache entry and re-translating"
        );
        let _ = std::fs::remove_file(&entry_path);
    }

    CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    (adapter.emit_fn)(container)
}

struct ShaderConverter<F> {
    converter_id: &'static str,
    emit_fn: F,
    invoked: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for ShaderConverter<F> {
    fn id(&self) -> &'static str {
        self.converter_id
    }

    fn version(&self) -> u32 {
        CONVERTER_VERSION
    }

    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.invoked.store(true, Ordering::Relaxed);
        let translated = (self.emit_fn)(&input[KEY_HEADER_BYTES..]).map_err(anyhow::Error::msg)?;
        let _tracy = pegasus_tracy::zone!("shader_cache::encode");
        Ok(encode_host_shader(&translated))
    }
}

fn pack_root_type(kind: RootType) -> u32 {
    match kind {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(tag) => 6u32.saturating_add(tag),
    }
}

fn unpack_root_type(encoded_tag: u32) -> RootType {
    match encoded_tag {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        other => RootType::Other(other - 6),
    }
}

struct BinaryWriter {
    buf: Vec<u8>,
}

impl BinaryWriter {
    fn new(magic: [u8; 4]) -> Self {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&magic);
        Self { buf }
    }

    fn put_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn put_f32(&mut self, value: f32) {
        self.put_u32(value.to_bits());
    }

    fn put_bytes(&mut self, data: &[u8]) {
        self.put_u32(data.len() as u32);
        self.buf.extend_from_slice(data);
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

struct BinaryReader<'a> {
    cursor: &'a [u8],
}

impl<'a> BinaryReader<'a> {
    fn new(raw: &'a [u8]) -> Self {
        Self { cursor: raw }
    }

    fn read_slice(&mut self, len: usize) -> Option<&'a [u8]> {
        let (chunk, tail) = self.cursor.split_at_checked(len)?;
        self.cursor = tail;
        Some(chunk)
    }

    fn read_u32(&mut self) -> Option<u32> {
        let raw: [u8; 4] = self.read_slice(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(raw))
    }

    fn read_u8_from_u32(&mut self) -> Option<u8> {
        u8::try_from(self.read_u32()?).ok()
    }

    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }

    fn read_bytes_vec(&mut self) -> Option<Vec<u8>> {
        let byte_len = self.read_u32()? as usize;
        Some(self.read_slice(byte_len)?.to_vec())
    }

    fn is_exhausted(&self) -> bool {
        self.cursor.is_empty()
    }
}

fn encode_host_shader(shader: &HostShader) -> Vec<u8> {
    let mut w = BinaryWriter::new(CODEC_MAGIC);
    let stage_idx = STAGE_TABLE
        .iter()
        .position(|&entry| entry == shader.stage)
        .unwrap_or(0) as u32;
    w.put_u32(stage_idx);
    w.put_bytes(&shader.dxil);

    w.put_u32(shader.user_data.len() as u32);
    for ud in &shader.user_data {
        w.put_u32(ud.index);
        w.put_u32(u32::from(ud.slot));
        w.put_u32(pack_root_type(ud.root));
        w.put_u32(ud.dword);
    }

    w.put_u32(shader.samplers.len() as u32);
    for raw_words in &shader.samplers {
        for &word in raw_words {
            w.put_u32(word);
        }
    }

    w.put_u32(shader.static_samplers.len() as u32);
    for samp in &shader.static_samplers {
        w.put_u32(samp.filter);
        w.put_u32(samp.address[0]);
        w.put_u32(samp.address[1]);
        w.put_u32(samp.address[2]);
        w.put_f32(samp.mip_lod_bias);
        w.put_u32(samp.max_anisotropy);
        w.put_u32(samp.comparison);
        w.put_u32(samp.border);
        w.put_f32(samp.min_lod);
        w.put_f32(samp.max_lod);
    }

    w.put_bytes(&shader.root_cbvs);
    w.put_bytes(&shader.root_srvs);
    w.put_bytes(&shader.root_uavs);

    w.put_u32(shader.root_indexed_views.len() as u32);
    for riv in &shader.root_indexed_views {
        w.put_u32(u32::from(riv.table_slot));
        w.put_u32(u32::from(riv.constant_slot));
        w.put_u32(riv.constant_dword);
        w.put_u32(riv.byte_offset);
        w.put_u32(u32::from(riv.shift));
    }

    w.put_u32(shader.half_views.len() as u32);
    for &(slot, dword) in &shader.half_views {
        w.put_u32(u32::from(slot));
        w.put_u32(dword);
    }
    w.put_u32(shader.half_accesses);
    w.put_u32(shader.lds_meetings[0]);
    w.put_u32(shader.lds_meetings[1]);

    w.put_u32(shader.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &shader.constant_reads {
        w.put_u32(u32::from(slot));
        w.put_u32(dword);
        w.put_u32(end);
        w.put_u32(computed);
    }

    w.put_u32(shader.slot_views.len() as u32);
    for &(slot, entry_idx) in &shader.slot_views {
        w.put_u32(u32::from(slot));
        w.put_u32(entry_idx);
    }

    w.put_u32(shader.promoted.len() as u32);
    for binding in &shader.promoted {
        w.put_u32(u32::from(binding.table_slot));
        w.put_u32(binding.table_dword);
        w.put_u32(binding.kind as u32);
        w.put_u32(binding.register);
        w.put_u32(binding.dxil_shape);
        w.put_u32(binding.comp_ty);
        w.put_u32(binding.cbv_bytes);
    }
    w.put_u32(u32::from(shader.writes_resource_heap));

    w.finish()
}

fn decode_host_shader(bytes: &[u8]) -> Option<HostShader> {
    let mut r = BinaryReader::new(bytes);
    if r.read_slice(4)? != CODEC_MAGIC {
        return None;
    }

    let stage = *STAGE_TABLE.get(r.read_u32()? as usize)?;
    let dxil = r.read_bytes_vec()?;

    let ud_count = r.read_u32()? as usize;
    let mut user_data = Vec::with_capacity(ud_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..ud_count {
        user_data.push(UserData {
            index: r.read_u32()?,
            slot: r.read_u8_from_u32()?,
            root: unpack_root_type(r.read_u32()?),
            dword: r.read_u32()?,
        });
    }

    let samp_count = r.read_u32()? as usize;
    let mut samplers = Vec::with_capacity(samp_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..samp_count {
        samplers.push([r.read_u32()?, r.read_u32()?, r.read_u32()?, r.read_u32()?]);
    }

    let static_count = r.read_u32()? as usize;
    let mut static_samplers = Vec::with_capacity(static_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..static_count {
        static_samplers.push(StaticSampler {
            filter: r.read_u32()?,
            address: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            mip_lod_bias: r.read_f32()?,
            max_anisotropy: r.read_u32()?,
            comparison: r.read_u32()?,
            border: r.read_u32()?,
            min_lod: r.read_f32()?,
            max_lod: r.read_f32()?,
        });
    }

    let root_cbvs = r.read_bytes_vec()?;
    let root_srvs = r.read_bytes_vec()?;
    let root_uavs = r.read_bytes_vec()?;

    let riv_count = r.read_u32()? as usize;
    let mut root_indexed_views = Vec::with_capacity(riv_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..riv_count {
        let table_slot = r.read_u8_from_u32()?;
        let constant_slot = r.read_u8_from_u32()?;
        let constant_dword = r.read_u32()?;
        let byte_offset = r.read_u32()?;
        let shift = r.read_u8_from_u32().filter(|&bits| bits < 32)?;
        root_indexed_views.push(RootIndexedView {
            table_slot,
            constant_slot,
            constant_dword,
            byte_offset,
            shift,
        });
    }

    let half_count = r.read_u32()? as usize;
    let mut half_views_out = Vec::with_capacity(half_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..half_count {
        half_views_out.push((r.read_u8_from_u32()?, r.read_u32()?));
    }

    let half_access_count = r.read_u32()?;
    let lds_meetings = [r.read_u32()?, r.read_u32()?];

    let const_count = r.read_u32()? as usize;
    let mut const_reads_out = Vec::with_capacity(const_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..const_count {
        const_reads_out.push((
            r.read_u8_from_u32()?,
            r.read_u32()?,
            r.read_u32()?,
            r.read_u32()?,
        ));
    }

    let slot_view_count = r.read_u32()? as usize;
    let mut slot_views_out = Vec::with_capacity(slot_view_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..slot_view_count {
        slot_views_out.push((r.read_u8_from_u32()?, r.read_u32()?));
    }

    let promoted_count = r.read_u32()? as usize;
    let mut promoted_out = Vec::with_capacity(promoted_count.min(MAX_PREALLOC_ITEMS));
    for _ in 0..promoted_count {
        let table_slot = r.read_u8_from_u32()?;
        let table_dword = r.read_u32()?;
        if table_dword % 8 != 0 {
            return None;
        }
        let kind = match r.read_u32()? {
            0 => PromotedKind::Cbv,
            1 => PromotedKind::Srv,
            2 => PromotedKind::Uav,
            3 => PromotedKind::RawCbvSrv,
            _ => return None,
        };
        let register = r.read_u32()?;
        let dxil_shape = r.read_u32()?;
        let comp_ty = r.read_u32()?;
        let cbv_bytes = r.read_u32()?;
        promoted_out.push(PromotedBinding {
            table_slot,
            table_dword,
            kind,
            register,
            dxil_shape,
            comp_ty,
            cbv_bytes,
        });
    }

    let writes_resource_heap = match r.read_u32()? {
        0 => false,
        1 => true,
        _ => return None,
    };

    if !r.is_exhausted() {
        return None;
    }

    Some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views: half_views_out,
        half_accesses: half_access_count,
        lds_meetings,
        constant_reads: const_reads_out,
        slot_views: slot_views_out,
        promoted: promoted_out,
        writes_resource_heap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_shader() -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x42, 0x43, 1, 2, 3, 4],
            user_data: vec![
                UserData {
                    index: 0,
                    slot: 2,
                    root: RootType::Table,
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
        }
    }

    #[test]
    fn binary_codec_round_trips_and_rejects_corruption() {
        let original = sample_shader();
        let encoded = encode_host_shader(&original);
        let decoded = decode_host_shader(&encoded).expect("valid PSH4 blob decodes");

        assert_eq!(decoded.stage, original.stage);
        assert_eq!(decoded.dxil, original.dxil);
        assert_eq!(decoded.user_data.len(), original.user_data.len());
        assert_eq!(decoded.user_data[1].root, RootType::Other(9));
        assert_eq!(decoded.samplers, original.samplers);
        assert_eq!(decoded.static_samplers.len(), 1);
        assert_eq!(decoded.static_samplers[0].mip_lod_bias, -0.25);
        assert_eq!(decoded.root_cbvs, original.root_cbvs);
        assert_eq!(decoded.root_srvs, original.root_srvs);
        assert_eq!(decoded.root_uavs, original.root_uavs);
        assert_eq!(decoded.root_indexed_views.len(), 1);
        assert_eq!(decoded.root_indexed_views[0].shift, 5);
        assert_eq!(decoded.half_views, original.half_views);
        assert_eq!(decoded.half_accesses, original.half_accesses);
        assert_eq!(decoded.lds_meetings, original.lds_meetings);
        assert_eq!(decoded.constant_reads, original.constant_reads);
        assert_eq!(decoded.slot_views, original.slot_views);
        assert_eq!(decoded.promoted, original.promoted);
        assert_eq!(decoded.writes_resource_heap, original.writes_resource_heap);

        // Unaligned table_dword in promoted binding rejected
        let mut bad_align = original.clone();
        bad_align.promoted[0].table_dword = 4;
        let bad_align_bytes = encode_host_shader(&bad_align);
        assert!(decode_host_shader(&bad_align_bytes).is_none());

        // Bad magic rejected
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xff;
        assert!(decode_host_shader(&bad_magic).is_none());

        // Truncation rejected
        assert!(decode_host_shader(&encoded[..encoded.len() - 1]).is_none());

        // Trailing garbage rejected
        let mut with_tail = encoded;
        with_tail.push(0xaa);
        assert!(decode_host_shader(&with_tail).is_none());
    }
}
