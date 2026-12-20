//! Portable subset of the recorded graphics stream. Rebuild every field
//! in the layout read by record::replay_state. V1 admits one specific
//! sequence of subobjects. Unknown subobjects, layouts and values fail
//! closed. In particular no alignment or struct padding ever crosses over.

use super::super::record::{self, Cursor, INPUT_LAYOUT};
use super::TitleGraphics;

// Names are emitted from this dictionary only. Never serialize a title string.
const SEMANTICS: &[&[u8]] = &[
    b"POSITION",
    b"COLOR",
    b"TEXCOORD",
    b"NORMAL",
    b"TANGENT",
    b"BLENDWEIGHT",
    b"BLENDINDICES",
];

struct Fields<'a> {
    source: Cursor<'a>,
    out: Vec<u8>,
}

impl Fields<'_> {
    fn put(&mut self, value: u32) {
        self.out.extend(value.to_le_bytes());
    }

    fn word(&mut self, valid: impl FnOnce(u32) -> bool) -> Option<u32> {
        let value = self.source.le_u32()?;
        valid(value).then_some(())?;
        self.put(value);
        Some(value)
    }

    fn flag(&mut self) -> Option<()> {
        self.word(|v| v <= 1).map(|_| ())
    }

    fn padding(&mut self, size: usize) -> Option<()> {
        self.source.take(size)?;
        self.out.resize(self.out.len() + size, 0);
        Some(())
    }

    fn header(&mut self, tag: u32, bytes: u32) -> Option<()> {
        self.word(|v| v == tag)?;
        self.word(|v| v == bytes)?;
        Some(())
    }

    fn blend(&mut self) -> Option<()> {
        self.header(8, 332)?;
        self.flag()?;
        self.flag()?;
        for _ in 0..8 {
            self.flag()?;
            self.word(|logic| logic == 0)?;
            for _ in 0..2 {
                for _ in 0..2 {
                    self.word(|factor| matches!(factor, 1..=11 | 14..=19))?;
                }
                self.word(|op| (1..=5).contains(&op))?;
            }
            self.word(|logic_op| logic_op == 4)?;
            let mask = self.source.byte()?;
            (mask <= 15).then_some(())?;
            self.out.push(mask);
            self.padding(3)?;
        }
        self.padding(4)
    }

    fn rasterizer(&mut self) -> Option<()> {
        self.header(10, 44)?;
        self.word(|fill| fill == 3)?;
        self.word(|cull| (1..=3).contains(&cull))?;
        self.flag()?;
        self.word(|bias| matches!(bias, 0 | 1 | 5))?;
        for max in [0.1, 4.0] {
            self.word(|bits| {
                let value = f32::from_bits(bits);
                bits == 0 || (0.00001..=max).contains(&value)
            })?;
        }
        self.flag()?;
        self.word(|multisample| multisample == 0)?;
        self.word(|smooth| smooth == 0)?;
        self.word(|forced_samples| forced_samples == 0)?;
        self.flag()
    }

    fn depth_stencil(&mut self) -> Option<()> {
        self.header(21, 60)?;
        self.flag()?;
        self.flag()?;
        self.word(|func| (1..=8).contains(&func))?;
        self.flag()?;
        // Two one-byte stencil masks.
        self.out.push(self.source.byte()?);
        self.out.push(self.source.byte()?);
        self.padding(2)?;
        for _ in 0..2 {
            // Fail, depth fail, pass, comparison.
            for _ in 0..4 {
                self.word(|v| (1..=8).contains(&v))?;
            }
        }
        self.flag()?;
        self.padding(4)
    }

    fn layout(&mut self) -> Option<()> {
        self.word(|tag| tag == INPUT_LAYOUT)?;
        let size = self.word(|n| n <= 4 + 32 * 40)? as usize;
        let start = self.out.len();
        let count = self.word(|n| (1..=32).contains(&n))?;
        for _ in 0..count {
            let n = self.source.le_u32()? as usize;
            let name = self.source.take(n)?;
            let semantic = SEMANTICS.iter().find(|&&known| known == name)?;
            self.put(semantic.len() as u32);
            self.out.extend_from_slice(semantic);
            self.word(|index| index < 32)?;
            self.word(|format| matches!(format, 2 | 6 | 10 | 16 | 17 | 24 | 28 | 30 | 41))?;
            self.word(|slot| slot < 32)?;
            self.word(|offset| offset < 2048 && offset % 4 == 0)?;
            self.word(|class| class == 0)?;
            self.word(|step| step == 0)?;
        }
        (self.out.len() - start == size).then_some(())
    }

    fn targets(&mut self) -> Option<()> {
        self.header(15, 36)?;
        let mut used = 0;
        for i in 0..8 {
            const ALLOWED: &[u32] = &[
                0, 2, 3, 10, 17, 24, 26, 28, 29, 34, 35, 41, 42, 49, 51, 54, 56, 57, 61, 62, 65,
                67, 86, 87, 115,
            ];
            let format = self.word(|v| ALLOWED.contains(&v))?;
            if format != 0 {
                used = i + 1;
            }
        }
        self.word(|n| (used..=8).contains(&n))?;
        self.header(16, 4)?;
        self.word(|v| matches!(v, 0 | 20 | 40 | 55 | 118))?;
        Some(())
    }
}

/// A canonical, pointer-free stream. The same filter is used when loading a
/// portable file, which must already have zeros in every padding position.
pub(super) fn rebuild(stream: &[u8]) -> Option<Vec<u8>> {
    let mut fields = Fields {
        source: Cursor(stream),
        out: Vec::with_capacity(640),
    };
    fields.blend()?;
    fields.header(9, 4)?;
    fields.word(|mask| mask == u32::MAX)?;
    fields.rasterizer()?;
    fields.depth_stencil()?;
    fields.header(17, 12)?;
    fields.word(|samples| samples == 1)?;
    fields.word(|quality| quality == 0)?;
    fields.padding(4)?;
    if fields.source.0.starts_with(&INPUT_LAYOUT.to_le_bytes()) {
        fields.layout()?;
    }
    fields.header(14, 4)?;
    fields.word(|topology| matches!(topology, 3 | 19))?;
    fields.targets()?;
    fields.source.is_empty().then_some(fields.out)
}

/// V1 always ends in target formats (8-byte header + 36 bytes) and depth
/// format (8 + 4). Play back everything except the targets through the
/// normal reader. Its target path probes the adapter, even during a key
/// lookup. Install the original formats directly for the CPU-only key.
pub(super) fn offline(stream: &[u8]) -> TitleGraphics {
    let (head, tail) = stream
        .split_last_chunk::<56>()
        .expect("validated V1 stream");
    let mut without_targets = head.to_vec();
    without_targets.extend_from_slice(&tail[44..]);
    let mut state = record::replay_state(&without_targets);
    let mut targets = Cursor(&tail[8..44]);
    for format in &mut state.targets.RTFormats {
        format.0 = crate::resource::pc_format(targets.le_u32().expect("validated format")) as i32;
    }
    state.targets.NumRenderTargets = targets.le_u32().expect("validated target count");
    state
}
