//! Pins of the clamp's CPU side, taken from the code before the rewrite.
//! Each test feeds a wide, fixed set of inputs through one function and
//! folds every answer into a 64-bit FNV-1a digest read from the earlier
//! code. The shader's bindings are pinned from its compiled program.
//!
//! The tests reach the module only through [`api`].

/// FNV-1a, one byte at a time.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, data: &[u8]) {
        for &byte in data {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn put(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
    fn maybe(&mut self, value: Option<u64>) {
        if let Some(v) = value {
            self.put(1);
            self.put(v);
        } else {
            self.put(0);
        }
    }
}

/// A small xorshift generator, so the sample is the same on every run.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The only place the tests touch the module's own names.
mod api {
    pub(super) fn shader_text() -> &'static str {
        super::super::SOURCE
    }
    /// The scratch bytes of a layout, or `None` where the clamp refuses it.
    pub(super) fn layout_bytes(
        kind: u32,
        stride: u32,
        records: u32,
        src_offset: u64,
        count_offset: Option<u64>,
    ) -> Option<u64> {
        super::super::validate_layout((kind, stride, records), src_offset, count_offset)
    }
    /// `None` for a program executed in parts, else its bound as a number.
    pub(super) fn bound_of(hash: &str) -> Option<u64> {
        super::super::bounded(hash).map(|b| b as u64)
    }
    /// Every listed program: those in parts, then those with a read bound.
    pub(super) fn listed() -> Vec<&'static str> {
        let mut all: Vec<&'static str> = super::super::OVER.to_vec();
        all.extend(super::super::BOUNDED.iter().map(|(h, _)| *h));
        all
    }
    pub(super) const IN_PARTS: u32 = super::super::IN_PARTS;
    #[cfg(feature = "diagnostics")]
    pub(super) const CHECK: u32 = super::super::CHECK_ONLY;
}

/// What the shader binds, read back from its compiled program: one group
/// of 64 threads, six constant words at b0, two structured `uint` views at
/// t0 and t1 and two at u0 and u1, all in space 0. This is the contract
/// with `root_layout` and with `dispatch`'s constants; what the shader
/// computes is pinned by `clamp_tests::on_device::proof`, whose digests
/// were recorded from the earlier text (this pin held that text's bytes).
#[test]
fn the_shader_binds_what_the_layer_gives() {
    use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DReflect};
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_SHADER_BUFFER_DESC, D3D12_SHADER_DESC, D3D12_SHADER_INPUT_BIND_DESC,
        D3D12_SHADER_VARIABLE_DESC, ID3D12ShaderReflection,
    };
    use windows::core::{Interface, s};

    let text = api::shader_text();
    let mut program: Option<ID3DBlob> = None;
    // SAFETY: the text and the literal names outlive the call.
    unsafe {
        D3DCompile(
            text.as_ptr().cast(),
            text.len(),
            None,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut program,
            None,
        )
    }
    .expect("the shader compiles");
    let program = program.expect("a program");
    // SAFETY: the blob's pointer and size describe its own bytes, alive
    // through the reflection's creation.
    let shape = unsafe {
        let mut made = std::ptr::null_mut();
        D3DReflect(
            program.GetBufferPointer(),
            program.GetBufferSize(),
            &ID3D12ShaderReflection::IID,
            &mut made,
        )
        .expect("a reflection");
        // The call handed over one reference of the interface asked for.
        ID3D12ShaderReflection::from_raw(made)
    };

    let mut group = [0u32; 3];
    // SAFETY: three out words, as the call writes.
    unsafe {
        shape.GetThreadGroupSize(
            Some(&mut group[0]),
            Some(&mut group[1]),
            Some(&mut group[2]),
        )
    };
    assert_eq!(group, [64, 1, 1], "threads per group");

    let mut whole = D3D12_SHADER_DESC::default();
    // SAFETY: a live reflection writing into our description.
    unsafe { shape.GetDesc(&mut whole) }.expect("the shader's description");
    // (kind of input, register, space, count, bytes per element)
    let mut bound = Vec::new();
    for index in 0..whole.BoundResources {
        let mut input = D3D12_SHADER_INPUT_BIND_DESC::default();
        // SAFETY: an index below the count the description gave.
        unsafe { shape.GetResourceBindingDesc(index, &mut input) }.expect("a binding");
        bound.push((
            input.Type.0,
            input.BindPoint,
            input.Space,
            input.BindCount,
            input.NumSamples,
        ));
    }
    bound.sort_unstable();
    // Constant buffer at b0; structured at t0, t1; read-write structured
    // at u0, u1, each element 4 bytes.
    assert_eq!(
        bound,
        [
            (0i32, 0u32, 0u32, 1u32, 0u32),
            (5, 0, 0, 1, 4),
            (5, 1, 0, 1, 4),
            (6, 0, 0, 1, 4),
            (6, 1, 0, 1, 4),
        ],
        "bindings"
    );

    // SAFETY: the reflection outlives its constant buffer's.
    let constants = unsafe { shape.GetConstantBufferByIndex(0) }.expect("the constants");
    let mut block = D3D12_SHADER_BUFFER_DESC::default();
    // SAFETY: as above.
    unsafe { constants.GetDesc(&mut block) }.expect("the constants' description");
    let mut offsets = Vec::new();
    for index in 0..block.Variables {
        // SAFETY: an index below the count the description gave.
        let variable = unsafe { constants.GetVariableByIndex(index) }.expect("a constant");
        let mut one = D3D12_SHADER_VARIABLE_DESC::default();
        // SAFETY: as above.
        unsafe { variable.GetDesc(&mut one) }.expect("a constant's description");
        offsets.push((one.StartOffset, one.Size));
    }
    assert_eq!(
        offsets,
        [(0, 4), (4, 4), (8, 4), (12, 4), (16, 4), (20, 4)],
        "six words in order"
    );
}

#[test]
fn the_constants_are_as_they_were() {
    assert_eq!(api::IN_PARTS, 4);
    #[cfg(feature = "diagnostics")]
    assert_eq!(api::CHECK, 8);
    assert_eq!(super::SPLIT, 4);
    assert_eq!(super::PART, 65_535);
    assert_eq!(super::PART_BYTES, 12);
}

#[test]
fn layouts_are_accepted_as_before() {
    let mut d = Digest::new();
    let mut dice = Dice(0x5851_f42d_4c95_7f2d);
    let kinds = [0u32, 1, 2, 3, 9, 10, 11, u32::MAX];
    for _ in 0..40_000 {
        let r = dice.roll();
        let kind = kinds[(r & 7) as usize];
        let stride = match (r >> 3) & 3 {
            0 => (r >> 8) as u32 & 0x3f,
            1 => [12u32, 16, 20, 24, 32][((r >> 8) % 5) as usize],
            2 => (r >> 8) as u32,
            _ => u32::MAX - ((r >> 8) as u32 & 7),
        };
        let records = match (r >> 5) & 3 {
            0 => (r >> 16) as u32 & 0xff,
            1 => (r >> 16) as u32,
            2 => 1,
            _ => u32::MAX >> ((r >> 40) & 15),
        };
        let src_offset = match (r >> 7) & 3 {
            0 => (r >> 24) & 0xfff,
            1 => ((r >> 24) & 0xfff) * 4,
            2 => r >> 2,
            _ => u64::MAX - ((r >> 24) & 7),
        };
        let count_offset = match (r >> 9) & 3 {
            0 => None,
            1 => Some((r >> 30) & 0x3ff),
            2 => Some(((r >> 30) & 0x3ff) * 4),
            _ => Some(u64::MAX - 3),
        };
        d.maybe(api::layout_bytes(
            kind,
            stride,
            records,
            src_offset,
            count_offset,
        ));
    }
    assert_eq!(d.0, 0x7c7804366d5f41b0, "layouts digest");
}

#[test]
fn programs_are_bounded_as_before() {
    let mut d = Digest::new();
    let listed = api::listed();
    d.put(listed.len() as u64);
    for hash in &listed {
        d.bytes(hash.as_bytes());
        d.maybe(api::bound_of(hash));
    }
    // Hashes not listed, and near misses of listed ones.
    let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
    for i in 0..5_000u64 {
        let hash = if i % 5 == 0 {
            let mut near = listed[(i / 5) as usize % listed.len()].to_owned();
            near.pop();
            near.push('x');
            near
        } else {
            format!("{:016x}", dice.roll())
        };
        d.maybe(api::bound_of(&hash));
    }
    for odd in ["", "0", "ffffffffffffffff", "0EA6FAC38D096770"] {
        d.maybe(api::bound_of(odd));
    }
    assert_eq!(d.0, 0x5cafd59d6873c533, "bounds digest");
}
