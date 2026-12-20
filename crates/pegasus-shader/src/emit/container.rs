//! The PC container around emitted DXIL: feature flags (`SFI0`), the
//! signatures (`ISG1`, `OSG1`), pipeline state validation (`PSV0`) and the
//! program (`DXIL`), laid out as validator version 1.6 lays them out, plus
//! the container hash that D3D12 checks.

/// One signature element: one row (D3D12 links stages by semantic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SigElement {
    pub name: String,
    pub index: u32,
    /// DXIL semantic kind (0 arbitrary, 1 vertex id, 3 position, 16 target...).
    pub kind: u8,
    /// DXIL component type (4 i32, 5 u32, 9 f32, 1 i1).
    pub comp: u8,
    /// DXIL interpolation mode (0 for none).
    pub interp: u8,
    /// Start row, if the element has a register.
    pub row: Option<u32>,
    pub col: u8,
    pub cols: u8,
    /// Components read (inputs) or written (outputs), relative to `col`.
    pub usage: u8,
    /// 16-bit on the console (declared 32-bit here).
    pub half: bool,
}

impl SigElement {
    fn system_value(&self) -> u32 {
        match self.kind {
            1 => 6,  // vertex id
            2 => 8,  // instance id
            3 => 1,  // position
            4 => 4,  // render target array index
            5 => 5,  // viewport array index
            6 => 2,  // clip distance
            7 => 3,  // cull distance
            10 => 7, // primitive id
            12 => 10,
            13 => 9, // front face
            14 => 66,
            15 => 70,
            16 => 64, // target
            17 => 65, // depth
            18 => 68,
            19 => 67,
            20 => 69,
            28 => 23, // barycentrics
            30 => 25, // cull primitive
            _ => 0,
        }
    }

    fn sig_comp(&self) -> u32 {
        match self.comp {
            1 | 5 => 1, // bool and u32
            4 => 2,
            9 => 3,
            _ => 0,
        }
    }

    /// Usage is relative to the semantic. Only the packed signature needs the offset.
    pub(super) fn component_mask(&self) -> u8 {
        (1u8 << self.cols) - 1
    }

    fn mask(&self) -> u8 {
        self.component_mask() << self.col
    }
}

fn words(out: &mut Vec<u8>, values: &[u32]) {
    for word in values {
        out.extend_from_slice(&word.to_le_bytes());
    }
}

/// `ISG1`/`OSG1`: 32-byte rows, then the names.
pub(crate) fn signature(elements: &[SigElement], input: bool) -> Vec<u8> {
    let rows_end = 8 + elements.len() * 32;
    let name_bytes = elements.iter().map(|e| e.name.len() + 1).sum::<usize>();
    let mut out = Vec::with_capacity(rows_end + name_bytes);
    words(&mut out, &[elements.len() as u32, 8]);
    out.resize(rows_end, 0);
    // Validator 1.6 emits semantic strings in element order (deduplicating only
    // system-value names) and orders signature rows by `(register, start_col)`
    // with unallocated rows placed at the end.
    let mut system_names = [0u32; 256];
    let mut rows = Vec::with_capacity(elements.len());
    for e in elements {
        let shared = &mut system_names[e.kind as usize];
        let offset = if *shared != 0 {
            *shared
        } else {
            let start = out.len() as u32;
            out.extend_from_slice(e.name.as_bytes());
            out.push(0);
            if e.kind != 0 {
                *shared = start;
            }
            start
        };
        rows.push((e, offset));
    }
    rows.sort_by_key(|(e, _)| (e.row.unwrap_or(u32::MAX), e.col));
    for (row, (e, offset)) in out[8..rows_end].chunks_exact_mut(32).zip(rows) {
        let used = e.usage << e.col;
        row[4..8].copy_from_slice(&offset.to_le_bytes());
        row[8..12].copy_from_slice(&e.index.to_le_bytes());
        row[12..16].copy_from_slice(&e.system_value().to_le_bytes());
        row[16..20].copy_from_slice(&e.sig_comp().to_le_bytes());
        row[20..24].copy_from_slice(&e.row.unwrap_or(u32::MAX).to_le_bytes());
        row[24] = e.mask();
        row[25] = if input { used } else { !used & 15 };
    }
    out
}

/// The most a mesh shader's outputs may take, in bytes (D3D12).
pub(crate) const MESH_OUTPUT_LIMIT: u64 = 32 * 1024;

/// A mesh shader's output size as the DXIL validator measures it against
/// [`MESH_OUTPUT_LIMIT`]: 4 bytes per component of every vertex element
/// and primitive element, times the maxima rounded up to multiples of 32.
pub(crate) fn mesh_output_bytes(
    vertex: &[SigElement],
    primitive: &[SigElement],
    max_vertices: u32,
    max_primitives: u32,
) -> u64 {
    fn padded_components(elements: &[SigElement], count: u32) -> u64 {
        let width = elements.iter().fold(0u64, |sum, e| sum + u64::from(e.cols));
        width * u64::from(count).next_multiple_of(32)
    }
    4 * (padded_components(vertex, max_vertices) + padded_components(primitive, max_primitives))
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 4 raw SRV, 7 raw UAV.
    pub kind: u32,
    pub space: u32,
    pub register: u32,
    /// DXIL resource kind (13 cbuffer, 14 sampler).
    pub dxil_kind: u32,
}

pub(crate) struct Psv<'a> {
    /// PSV shader kind: 0 pixel, 1 vertex, 2 geometry, 5 compute.
    pub stage: u8,
    /// Vertex: writes `SV_Position`. Pixel: writes depth.
    pub flag: bool,
    pub inputs: &'a [SigElement],
    pub outputs: &'a [SigElement],
    /// Mesh: per-primitive outputs.
    pub prims: &'a [SigElement],
    /// Mesh: its state and the group-shared bytes it declares.
    pub mesh: Option<(super::shader::Mesh, u32)>,
    /// Geometry (triangles in, triangle strips out on stream 0): its
    /// maximum vertex count. `flag`: writes `SV_Position`.
    pub geometry: Option<u32>,
    pub bindings: &'a [Binding],
    /// Compute: thread-group size and required wave size.
    pub threads: [u32; 3],
    pub wave_size: Option<u32>,
}

// The dependency matrix includes gaps, but stops at the last live column.
fn extent(elements: &[SigElement]) -> (u32, u32) {
    let mut vectors = 0;
    let mut scalars = 0;
    for e in elements {
        if let Some(row) = e.row {
            vectors = vectors.max(row + 1);
            scalars = scalars.max(row * 4 + u32::from(e.col) + u32::from(e.cols));
        }
    }
    (vectors, scalars)
}

/// PSV records reference the first occurrence of a semantic index across all stages.
fn semantic_index(table: &mut Vec<u32>, value: u32) -> usize {
    if let Some(slot) = table.iter().position(|&existing| existing == value) {
        return slot;
    }
    let slot = table.len();
    table.push(value);
    slot
}

/// `PSV0` with runtime info version 2 (validator 1.6).
pub(crate) fn psv(p: &Psv) -> Vec<u8> {
    let (in_vectors, ni) = extent(p.inputs);
    let (out_vectors, no) = extent(p.outputs);
    let count = p.inputs.len() + p.outputs.len() + p.prims.len();
    let mut out = Vec::with_capacity(72 + p.bindings.len() * 24 + count * 24);

    // The first 16 bytes are a stage-specific union. Bytes 26..28
    // encode either mesh output layout or the geometry vertex limit.
    let mut stage = [0u8; 16];
    let mut layout = [0u8; 2];
    let mut prim_count = 0;
    stage[0] = u8::from(p.flag);
    stage[1] = u8::from(
        p.stage == 0
            && p.inputs
                .iter()
                .any(|e| e.kind == 12 || matches!(e.interp, 6 | 7)),
    );
    if let Some((mesh, shared)) = p.mesh {
        stage[..4].copy_from_slice(&shared.to_le_bytes());
        stage[12..14].copy_from_slice(&(mesh.max_vertices as u16).to_le_bytes());
        stage[14..].copy_from_slice(&(mesh.max_primitives as u16).to_le_bytes());
        layout = [extent(p.prims).0 as u8, mesh.topology];
        prim_count = p.prims.len() as u8;
    }
    if let Some(limit) = p.geometry {
        stage[..12].copy_from_slice(&[3, 0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0]); // triangles, strip, stream 0
        stage[12] = p.flag.into();
        layout = (limit as u16).to_le_bytes();
    }

    words(&mut out, &[48]);
    out.extend_from_slice(&stage);
    words(
        &mut out,
        &[p.wave_size.unwrap_or(0), p.wave_size.unwrap_or(u32::MAX)],
    );
    out.extend([p.stage, 0, layout[0], layout[1]]);
    out.extend([
        p.inputs.len() as u8,
        p.outputs.len() as u8,
        prim_count,
        in_vectors as u8,
    ]);
    out.extend([out_vectors as u8, 0, 0, 0]);
    words(&mut out, &p.threads);
    words(&mut out, &[p.bindings.len() as u32]);
    if !p.bindings.is_empty() {
        words(&mut out, &[24]);
        for b in p.bindings {
            words(
                &mut out,
                &[b.kind, b.space, b.register, b.register, b.dxil_kind, 0],
            );
        }
    }
    // Names of arbitrary semantics (system values use ""), then indices.
    // Validator 1.6's PSV string table appends each arbitrary element's name
    // in element order (without deduplicating repeated semantic names across
    // elements or stages); deduplicating causes dxil.dll to reject PSV0 when
    // e.g. a geometry shader forwards TEXCOORD from input to output.
    let mut strings = vec![0u8];
    let mut indices = Vec::new();
    let mut rows = Vec::with_capacity(count * 16);
    for e in p.inputs.iter().chain(p.outputs).chain(p.prims) {
        let name = if e.kind == 0 {
            let at = strings.len();
            strings.extend(e.name.bytes());
            strings.push(0);
            at
        } else {
            0
        };
        let index = semantic_index(&mut indices, e.index);
        let (row, cols) = e
            .row
            .map_or((0, e.cols), |r| (r as u8, 0x40 | (e.col << 4) | e.cols));
        words(&mut rows, &[name as u32, index as u32]);
        rows.extend([1, row, cols, e.kind, e.sig_comp() as u8, e.interp, 0, 0]);
    }
    let padded = strings.len().next_multiple_of(4);
    words(&mut out, &[padded as u32]);
    out.extend_from_slice(&strings);
    out.resize(out.len() + padded - strings.len(), 0);
    words(&mut out, &[indices.len() as u32]);
    words(&mut out, &indices);
    if !rows.is_empty() {
        words(&mut out, &[16]);
        out.extend_from_slice(&rows);
    }

    // Every active input uses the same output bitset. Only the last
    // input vector can need zero rows for its trailing columns.
    if in_vectors != 0 && out_vectors != 0 {
        let stride = out_vectors.div_ceil(8);
        let start = out.len();
        let end = start + in_vectors as usize * 16 * stride as usize;
        out.reserve(end - start);
        if ni != 0 {
            for word in 0..stride {
                let bits = no.saturating_sub(32 * word).min(32);
                words(&mut out, &[((1u64 << bits) - 1) as u32]);
            }
            let row = start..out.len();
            for _ in 1..ni {
                out.extend_from_within(row.clone());
            }
        }
        out.resize(end, 0);
    }
    out
}

/// The container: parts in order, hashed.
pub(crate) fn build(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = 32 + 4 * parts.len();
    let total = header
        + parts
            .iter()
            .map(|(_, bytes)| 8 + bytes.len())
            .sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.resize(20, 0);
    words(&mut out, &[1, total as u32, parts.len() as u32]);
    out.resize(header, 0);
    for (i, &(tag, data)) in parts.iter().enumerate() {
        // Record actual byte positions, including unaligned part boundaries.
        let entry = 32 + i * 4;
        let at = out.len() as u32;
        out[entry..entry + 4].copy_from_slice(&at.to_le_bytes());
        out.extend_from_slice(tag);
        words(&mut out, &[data.len() as u32]);
        out.extend_from_slice(data);
    }
    let digest = hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

/// Per-round schedule `(message_word_idx, sine_table_word, rotate_bits)` for RFC 1321 MD5.
const MD5_ROUND_1: [(usize, u32, u32); 16] = [
    (0, 0xd76aa478, 7),
    (1, 0xe8c7b756, 12),
    (2, 0x242070db, 17),
    (3, 0xc1bdceee, 22),
    (4, 0xf57c0faf, 7),
    (5, 0x4787c62a, 12),
    (6, 0xa8304613, 17),
    (7, 0xfd469501, 22),
    (8, 0x698098d8, 7),
    (9, 0x8b44f7af, 12),
    (10, 0xffff5bb1, 17),
    (11, 0x895cd7be, 22),
    (12, 0x6b901122, 7),
    (13, 0xfd987193, 12),
    (14, 0xa679438e, 17),
    (15, 0x49b40821, 22),
];
const MD5_ROUND_2: [(usize, u32, u32); 16] = [
    (1, 0xf61e2562, 5),
    (6, 0xc040b340, 9),
    (11, 0x265e5a51, 14),
    (0, 0xe9b6c7aa, 20),
    (5, 0xd62f105d, 5),
    (10, 0x02441453, 9),
    (15, 0xd8a1e681, 14),
    (4, 0xe7d3fbc8, 20),
    (9, 0x21e1cde6, 5),
    (14, 0xc33707d6, 9),
    (3, 0xf4d50d87, 14),
    (8, 0x455a14ed, 20),
    (13, 0xa9e3e905, 5),
    (2, 0xfcefa3f8, 9),
    (7, 0x676f02d9, 14),
    (12, 0x8d2a4c8a, 20),
];
const MD5_ROUND_3: [(usize, u32, u32); 16] = [
    (5, 0xfffa3942, 4),
    (8, 0x8771f681, 11),
    (11, 0x6d9d6122, 16),
    (14, 0xfde5380c, 23),
    (1, 0xa4beea44, 4),
    (4, 0x4bdecfa9, 11),
    (7, 0xf6bb4b60, 16),
    (10, 0xbebfbc70, 23),
    (13, 0x289b7ec6, 4),
    (0, 0xeaa127fa, 11),
    (3, 0xd4ef3085, 16),
    (6, 0x04881d05, 23),
    (9, 0xd9d4d039, 4),
    (12, 0xe6db99e5, 11),
    (15, 0x1fa27cf8, 16),
    (2, 0xc4ac5665, 23),
];
const MD5_ROUND_4: [(usize, u32, u32); 16] = [
    (0, 0xf4292244, 6),
    (7, 0x432aff97, 10),
    (14, 0xab9423a7, 15),
    (5, 0xfc93a039, 21),
    (12, 0x655b59c3, 6),
    (3, 0x8f0ccc92, 10),
    (10, 0xffeff47d, 15),
    (1, 0x85845dd1, 21),
    (8, 0x6fa87e4f, 6),
    (15, 0xfe2ce6e0, 10),
    (6, 0xa3014314, 15),
    (13, 0x4e0811a1, 21),
    (4, 0xf7537e82, 6),
    (11, 0xbd3af235, 10),
    (2, 0x2ad7d2bb, 15),
    (9, 0xeb86d391, 21),
];

/// Computes the DXBC container digest checked by D3D12: RFC 1321 MD5 with DXBC's
/// custom tail framing (bit length in word 0 and `(len << 1) | 1` in word 15).
pub(crate) fn hash(data: &[u8]) -> [u8; 16] {
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let (full_blocks, rem) = data.as_chunks::<64>();
    for blk in full_blocks {
        compress_dxbc_block(&mut state, blk);
    }

    let bit_len_le = ((data.len() as u32) << 3).to_le_bytes();
    let tag_le = (((data.len() as u32) << 1) | 1).to_le_bytes();
    if rem.len() < 56 {
        let mut final_blk = [0u8; 64];
        final_blk[0..4].copy_from_slice(&bit_len_le);
        final_blk[4..4 + rem.len()].copy_from_slice(rem);
        final_blk[4 + rem.len()] = 0x80;
        final_blk[60..64].copy_from_slice(&tag_le);
        compress_dxbc_block(&mut state, &final_blk);
    } else {
        let mut penult_blk = [0u8; 64];
        penult_blk[..rem.len()].copy_from_slice(rem);
        penult_blk[rem.len()] = 0x80;
        compress_dxbc_block(&mut state, &penult_blk);

        let mut final_blk = [0u8; 64];
        final_blk[0..4].copy_from_slice(&bit_len_le);
        final_blk[60..64].copy_from_slice(&tag_le);
        compress_dxbc_block(&mut state, &final_blk);
    }

    let bytes = state.map(u32::to_le_bytes);
    std::array::from_fn(|i| bytes[i / 4][i % 4])
}

#[inline]
fn md5_mix(a: u32, b: u32, aux: u32, word: u32, k: u32, shift: u32) -> u32 {
    b.wrapping_add(
        a.wrapping_add(aux)
            .wrapping_add(k)
            .wrapping_add(word)
            .rotate_left(shift),
    )
}

#[inline]
fn compress_dxbc_block(acc: &mut [u32; 4], raw: &[u8; 64]) {
    let words: [u32; 16] = std::array::from_fn(|idx| {
        let off = idx * 4;
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    });
    let [mut a, mut b, mut c, mut d] = *acc;

    for &(w, k, s) in &MD5_ROUND_1 {
        let next_b = md5_mix(a, b, d ^ (b & (c ^ d)), words[w], k, s);
        a = d;
        d = c;
        c = b;
        b = next_b;
    }
    for &(w, k, s) in &MD5_ROUND_2 {
        let next_b = md5_mix(a, b, c ^ (d & (b ^ c)), words[w], k, s);
        a = d;
        d = c;
        c = b;
        b = next_b;
    }
    for &(w, k, s) in &MD5_ROUND_3 {
        let next_b = md5_mix(a, b, b ^ c ^ d, words[w], k, s);
        a = d;
        d = c;
        c = b;
        b = next_b;
    }
    for &(w, k, s) in &MD5_ROUND_4 {
        let next_b = md5_mix(a, b, c ^ (b | !d), words[w], k, s);
        a = d;
        d = c;
        c = b;
        b = next_b;
    }

    acc[0] = acc[0].wrapping_add(a);
    acc[1] = acc[1].wrapping_add(b);
    acc[2] = acc[2].wrapping_add(c);
    acc[3] = acc[3].wrapping_add(d);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent textbook DXBC-MD5 oracle computing `T[i]` dynamically via `sin()`.
    fn dxbc_md5_oracle(input: &[u8]) -> [u8; 16] {
        const SHIFTS: [[u32; 4]; 4] = [
            [7, 12, 17, 22],
            [5, 9, 14, 20],
            [4, 11, 16, 23],
            [6, 10, 15, 21],
        ];
        let total = input.len();
        let rem_len = total & 63;
        let mut padded = Vec::with_capacity(total + 128);
        padded.extend_from_slice(&input[..total - rem_len]);
        if rem_len < 56 {
            padded.extend_from_slice(&((total as u32) << 3).to_le_bytes());
            padded.extend_from_slice(&input[total - rem_len..]);
            padded.push(0x80);
            padded.resize((total - rem_len) + 60, 0);
        } else {
            padded.extend_from_slice(&input[total - rem_len..]);
            padded.push(0x80);
            padded.resize((total - rem_len) + 64, 0);
            padded.extend_from_slice(&((total as u32) << 3).to_le_bytes());
            padded.resize((total - rem_len) + 124, 0);
        }
        padded.extend_from_slice(&(((total as u32) << 1) | 1).to_le_bytes());

        let mut h = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        for blk in padded.chunks_exact(64) {
            let m: [u32; 16] = std::array::from_fn(|j| {
                u32::from_le_bytes(blk[j * 4..j * 4 + 4].try_into().unwrap())
            });
            let [mut a, mut b, mut c, mut d] = h;
            for step in 0..64usize {
                let phase = step >> 4;
                let (func, idx) = match phase {
                    0 => ((b & c) | (!b & d), step),
                    1 => ((d & b) | (!d & c), (5 * step + 1) & 15),
                    2 => (b ^ c ^ d, (3 * step + 5) & 15),
                    _ => (c ^ (b | !d), (7 * step) & 15),
                };
                let t_val = (((step + 1) as f64).sin().abs() * 4_294_967_296.0) as u32;
                let rot = SHIFTS[phase][step & 3];
                let sum = a
                    .wrapping_add(func)
                    .wrapping_add(t_val)
                    .wrapping_add(m[idx])
                    .rotate_left(rot);
                a = d;
                d = c;
                c = b;
                b = b.wrapping_add(sum);
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
        }
        let mut digest = [0u8; 16];
        for (idx, word) in h.into_iter().enumerate() {
            digest[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        digest
    }

    #[test]
    fn md5_tables_and_the_container_digest_hold_known_values() {
        let all_rounds = [MD5_ROUND_1, MD5_ROUND_2, MD5_ROUND_3, MD5_ROUND_4];
        for (phase, table) in all_rounds.iter().enumerate() {
            for (slot, &(_, k_const, _)) in table.iter().enumerate() {
                let step = phase * 16 + slot;
                let oracle_k = (((step + 1) as f64).sin().abs() * 4_294_967_296.0) as u32;
                assert_eq!(k_const, oracle_k, "sine constant mismatch at step {step}");
            }
        }
        let sample: Vec<u8> = (0..4096usize)
            .map(|idx| ((idx.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
            .collect();
        for size in (0..=200).chain([511, 512, 1023, 1024, 4096]) {
            assert_eq!(
                hash(&sample[..size]),
                dxbc_md5_oracle(&sample[..size]),
                "DXBC digest divergence at byte length {size}",
            );
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn time_the_container_digest() {
        use std::time::Instant;
        let data: Vec<u8> = (0..(512 * 1024usize))
            .map(|idx| ((idx.wrapping_mul(73).wrapping_add(11)) & 0xff) as u8)
            .collect();
        let rounds = 100usize;

        let start_oracle = Instant::now();
        let mut oracle_out = [0u8; 16];
        for _pass in 0..rounds {
            oracle_out = dxbc_md5_oracle(&data);
        }
        let oracle_ms = start_oracle.elapsed().as_secs_f64() * 1e3;

        let start_fast = Instant::now();
        let mut fast_out = [0u8; 16];
        for _pass in 0..rounds {
            fast_out = hash(&data);
        }
        let fast_ms = start_fast.elapsed().as_secs_f64() * 1e3;
        assert_eq!(oracle_out, fast_out);
        eprintln!(
            "dxbc hash ({rounds} x 512 KiB): oracle={oracle_ms:.2} ms, fast={fast_ms:.2} ms ({:.2}x)",
            oracle_ms / fast_ms.max(f64::EPSILON),
        );
    }
}

#[test]
fn psv_index_slots_follow_first_occurrence() {
    let mut table = Vec::new();
    let slots = [8, 2, 8, 0, 2, 8].map(|index| semantic_index(&mut table, index));
    assert_eq!(slots, [0, 1, 0, 2, 1, 0]);
    assert_eq!(table, [8, 2, 0]);
}

#[test]
fn signature_names_precede_register_sorting() {
    let mut e = SigElement {
        name: "A".into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(2),
        col: 1,
        cols: 2,
        usage: 1,
        half: false,
    };
    for (cols, mask) in [(1, 1), (2, 3), (3, 7), (4, 15)] {
        for col in 0..=4 - cols {
            let packed = SigElement {
                cols,
                col,
                ..e.clone()
            };
            assert_eq!(packed.component_mask(), mask);
            assert_eq!(packed.mask(), mask << col);
        }
    }
    assert_eq!(
        mesh_output_bytes(std::slice::from_ref(&e), &[], u32::MAX, 0),
        8u64 << 32
    );
    let mut elements = vec![e.clone()];
    e.row = Some(0);
    elements.push(e.clone());
    e.kind = 3;
    e.name = "SV_Position".into();
    e.row = None;
    elements.extend([e.clone(), e]);
    let bytes = signature(&elements, false);
    // Arbitrary names repeat, system names share a single offset.
    assert_eq!(&bytes[136..], b"A\0A\0SV_Position\0");
    let offsets: Vec<_> = bytes[8..136]
        .chunks_exact(32)
        .map(|row| crate::dxbc::u32_at(row, 4).unwrap())
        .collect();
    assert_eq!(offsets, [138, 136, 140, 140]);
    assert_eq!(&bytes[32..34], &[0b0110, 0b1101]);
}
