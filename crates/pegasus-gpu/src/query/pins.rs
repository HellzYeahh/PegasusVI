//! Pins of the query heaps' CPU side, taken from the code before the
//! rewrite: heaps made through the device method, the answers a resolve
//! names, and what a landed answer reads. Every answer is folded into a
//! 64-bit FNV-1a digest read from the earlier code.
//!
//! The tests reach the module only through [`api`].

struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }
    fn put(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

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
    use crate::object::{Iid, This};

    /// A heap of `count` queries of heap type `heap_type`, made as the title
    /// makes one; `None` if refused.
    pub(super) fn make(heap_type: u32, count: u32) -> Option<This> {
        let desc: [u32; 3] = [heap_type, count, 0];
        let iid: Iid = super::super::HEAP_INTERFACES[0];
        let mut made: This = std::ptr::null();
        let hr = super::super::create(std::ptr::null(), desc.as_ptr().cast(), &iid, &mut made);
        (hr >= 0 && !made.is_null()).then_some(made)
    }
    /// A null description is refused with this result.
    pub(super) fn make_null() -> i32 {
        let iid: Iid = super::super::HEAP_INTERFACES[0];
        let mut made: This = std::ptr::null();
        super::super::create(std::ptr::null(), std::ptr::null(), &iid, &mut made)
    }
    /// The answers a `ResolveQueryData` names: their addresses, as offsets
    /// from the heap's first answer, and the first answer's address; `None`
    /// if the layer does not answer it.
    pub(super) fn resolve(
        heap: This,
        kind: u32,
        first: u32,
        n: u32,
    ) -> Option<(usize, Vec<usize>)> {
        let base = super::super::resolved(heap, kind, 0, 1).map(|(_, at)| at.first().copied());
        let (_, at) = super::super::resolved(heap, kind, first, n)?;
        let base = base.flatten().unwrap_or(0);
        Some((base, at.iter().map(|a| a.wrapping_sub(base)).collect()))
    }
    pub(super) fn landed(at: usize) -> u64 {
        super::super::landed(at)
    }
    pub(super) fn release(heap: This) {
        super::super::release(heap);
    }
    pub(super) const OLD: u64 = super::super::UNCOUNTED;
    pub(super) const TYPES: [u32; 4] = [
        super::super::OCCLUSION,
        super::super::BINARY_OCCLUSION,
        super::super::TIMESTAMP,
        super::super::PIPELINE_STATISTICS,
    ];
}

#[test]
fn heaps_answer_resolves_as_before() {
    assert_eq!(api::TYPES, [0, 1, 2, 3]);
    assert_eq!(api::OLD, 1 << 20);
    let mut d = Digest::new();
    d.put(api::make_null() as u32 as u64);
    let mut dice = Dice(0x7a3c_91e5_0b2d_4f68);
    for heap_type in [0u32, 1, 2, 3, 7] {
        for count in [0u32, 1, 2, 7, 64, 513] {
            let Some(heap) = api::make(heap_type, count) else {
                d.put(u64::MAX);
                continue;
            };
            for _ in 0..200u32 {
                let r = dice.roll();
                let kind = [0u32, 0, 0, 1, 2, 3, 9][(r % 7) as usize];
                let first = match (r >> 8) % 4 {
                    0 => 0,
                    1 => ((r >> 16) % u64::from(count.max(1) + 4)) as u32,
                    2 => u32::MAX - ((r >> 16) % 4) as u32,
                    _ => ((r >> 16) % 600) as u32,
                };
                let n = match (r >> 32) % 4 {
                    0 => 0,
                    1 => 1,
                    2 => ((r >> 40) % 600) as u32,
                    _ => u32::MAX,
                };
                match api::resolve(heap, kind, first, n) {
                    None => d.put(1),
                    Some((base, offsets)) => {
                        d.put(offsets.len() as u64);
                        offsets.iter().for_each(|&o| d.put(o as u64));
                        for at in offsets.iter().take(3) {
                            d.put(api::landed(base.wrapping_add(*at)));
                        }
                    }
                }
            }
            api::release(heap);
        }
    }
    assert_eq!(d.0, 0x9a5f_d54f_0f25_653b, "resolves digest");
}
