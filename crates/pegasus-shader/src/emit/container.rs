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

    fn mask(&self) -> u8 {
        ((1u8 << self.cols) - 1) << self.col
    }
}

/// `ISG1`/`OSG1`: 32-byte rows, then the names.
pub(crate) fn signature(elements: &[SigElement], input: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((elements.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    // Validator 1.6 emits semantic strings in element order (deduplicating only
    // system-value names) and orders signature rows by `(register, start_col)`
    // with unallocated rows placed at the end.
    let mut offsets: Vec<u32> = Vec::new();
    let mut next = 8 + 32 * elements.len() as u32;
    let mut names = Vec::new();
    for (i, e) in elements.iter().enumerate() {
        let shared = (e.kind != 0)
            .then(|| (0..i).find(|&j| elements[j].kind == e.kind))
            .flatten();
        match shared {
            Some(j) => offsets.push(offsets[j]),
            None => {
                offsets.push(next);
                next += e.name.len() as u32 + 1;
                names.push(&e.name);
            }
        }
    }
    let mut order: Vec<usize> = (0..elements.len()).collect();
    order.sort_by(|&lhs, &rhs| {
        let a = &elements[lhs];
        let b = &elements[rhs];
        a.row
            .unwrap_or(u32::MAX)
            .cmp(&b.row.unwrap_or(u32::MAX))
            .then_with(|| a.col.cmp(&b.col))
    });
    for i in order {
        let (e, offset) = (&elements[i], offsets[i]);
        let used = e.usage << e.col;
        let rw = if input { used } else { !used & 0xf };
        for v in [
            0,
            offset,
            e.index,
            e.system_value(),
            e.sig_comp(),
            e.row.unwrap_or(u32::MAX),
        ] {
            out.extend(v.to_le_bytes());
        }
        out.extend([e.mask(), rw, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    for name in names {
        out.extend(name.as_bytes());
        out.push(0);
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
    let scalars = |els: &[SigElement]| els.iter().map(|e| u64::from(e.cols)).sum::<u64>();
    let align = |n: u32| u64::from(n).next_multiple_of(32);
    4 * (scalars(vertex) * align(max_vertices) + scalars(primitive) * align(max_primitives))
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

/// `PSV0` with runtime info version 2 (validator 1.6).
pub(crate) fn psv(p: &Psv) -> Vec<u8> {
    let vectors = |els: &[SigElement]| {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0)
    };
    let (in_vectors, out_vectors) = (vectors(p.inputs), vectors(p.outputs));
    let mut out = Vec::new();
    let u32s = |out: &mut Vec<u8>, vs: &[u32]| {
        for v in vs {
            out.extend(v.to_le_bytes());
        }
    };
    u32s(&mut out, &[48]);
    let mut info = [0u8; 48];
    info[0] = u8::from(p.flag);
    if p.stage == 0 {
        // PSInfo.SampleFrequency: an input interpolated per sample, or the
        // sample index.
        info[1] = u8::from(
            p.inputs
                .iter()
                .any(|e| matches!(e.interp, 6 | 7) || e.kind == 12),
        );
    }
    let (min, max) = p.wave_size.map_or((0, u32::MAX), |n| (n, n));
    info[16..20].copy_from_slice(&min.to_le_bytes());
    info[20..24].copy_from_slice(&max.to_le_bytes());
    info[24] = p.stage;
    for (k, n) in p.threads.into_iter().enumerate() {
        info[36 + 4 * k..40 + 4 * k].copy_from_slice(&n.to_le_bytes());
    }
    info[28] = p.inputs.len() as u8;
    info[29] = p.outputs.len() as u8;
    info[31] = in_vectors as u8;
    info[32] = out_vectors as u8;
    if let Some((mesh, shared)) = p.mesh {
        info[0..4].copy_from_slice(&shared.to_le_bytes());
        info[12..14].copy_from_slice(&(mesh.max_vertices as u16).to_le_bytes());
        info[14..16].copy_from_slice(&(mesh.max_primitives as u16).to_le_bytes());
        info[26] = vectors(p.prims) as u8;
        info[27] = mesh.topology;
        info[30] = p.prims.len() as u8;
    }
    if let Some(max_vertices) = p.geometry {
        // Input primitive (3: triangles), output topology (5: triangle
        // strips), stream mask, position written; the vertex maximum.
        info[0..4].copy_from_slice(&3u32.to_le_bytes());
        info[4..8].copy_from_slice(&5u32.to_le_bytes());
        info[8..12].copy_from_slice(&1u32.to_le_bytes());
        info[12] = u8::from(p.flag);
        info[26..28].copy_from_slice(&(max_vertices as u16).to_le_bytes());
    }
    out.extend(info);
    u32s(&mut out, &[p.bindings.len() as u32]);
    if !p.bindings.is_empty() {
        u32s(&mut out, &[24]);
        for b in p.bindings {
            u32s(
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
    let mut indices: Vec<u32> = Vec::new();
    let mut elements = Vec::new();
    for e in p.inputs.iter().chain(p.outputs).chain(p.prims) {
        let name = if e.kind == 0 {
            let at = strings.len();
            strings.extend(e.name.bytes());
            strings.push(0);
            at
        } else {
            0
        };
        let index = match indices.iter().position(|&i| i == e.index) {
            Some(at) => at,
            None => {
                indices.push(e.index);
                indices.len() - 1
            }
        };
        let (start, alloc) = match e.row {
            Some(r) => (r as u8, 0x40 | (e.col << 4)),
            None => (0, 0),
        };
        elements.push((name as u32, index as u32, start, e.cols | alloc, e));
    }
    strings.resize(strings.len().next_multiple_of(4), 0);
    u32s(&mut out, &[strings.len() as u32]);
    out.extend(&strings);
    u32s(&mut out, &[indices.len() as u32]);
    u32s(&mut out, &indices);
    if !elements.is_empty() {
        u32s(&mut out, &[16]);
        for (name, index, start, cols, e) in elements {
            u32s(&mut out, &[name, index]);
            out.extend([1, start, cols, e.kind, e.sig_comp() as u8, e.interp, 0, 0]);
        }
    }
    // Input-to-output dependencies, as the view-id state declares them:
    // every output scalar on every input scalar.
    if in_vectors > 0 && out_vectors > 0 {
        let scalars = |els: &[SigElement]| {
            els.iter()
                .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                .max()
                .unwrap_or(0)
        };
        let (ni, no) = (scalars(p.inputs), scalars(p.outputs));
        let per = (out_vectors * 4).div_ceil(32);
        for i in 0..in_vectors * 4 {
            for k in 0..per {
                let bits = if i < ni {
                    no.saturating_sub(32 * k).min(32)
                } else {
                    0
                };
                let mask = if bits == 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                };
                u32s(&mut out, &[mask]);
            }
        }
    }
    out
}

/// The container: parts in order, hashed.
pub(crate) fn build(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend(b"DXBC");
    out.extend([0; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend(*fourcc);
        out.extend((d.len() as u32).to_le_bytes());
        out.extend(*d);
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

    let mut out = [0; 16];
    for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        o.copy_from_slice(&s.to_le_bytes());
    }
    out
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
