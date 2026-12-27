//! Pins of the pieces' bookkeeping, taken from the code before the rewrite.
//! Each test drives a wide, fixed sequence of operations through one part of
//! the table and folds every answer into a 64-bit FNV-1a digest; the
//! expected digests were read from the earlier code, so an answer that
//! changes for any input in the sequence fails the test.
//!
//! The tests reach the module only through [`api`]: a rewrite that renames
//! the module's own items changes that shim and nothing else.

/// FNV-1a over the answers, one `u64` at a time.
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
        self.0 >> 8
    }
    fn below(&mut self, bound: u64) -> u64 {
        self.roll() % bound
    }
}

/// The only place the tests touch the module's own names.
mod api {
    use super::super::gaps::{Gaps, open_run};
    use super::super::ledger::{Ledger, Record, Waiting};

    pub(super) const LARGE: u64 = super::super::LARGE;
    pub(super) const UNITS: u32 = super::super::LARGE_UNITS;
    pub(super) const UNIT: u64 = super::super::UNIT;

    /// One large buffer's free units.
    pub(super) struct Free(Gaps);

    impl Free {
        pub(super) fn whole() -> Self {
            Free(Gaps::spanning(UNITS))
        }
        pub(super) fn take(&mut self, n: u32) -> Option<u32> {
            self.0.claim(n)
        }
        pub(super) fn give(&mut self, first: u32, n: u32) {
            self.0.restore(first, n)
        }
        /// The free runs, in order: first unit and length.
        pub(super) fn runs(&self) -> Vec<(u32, u32)> {
            self.0.list()
        }
    }

    /// The table of pieces, with no buffers behind them.
    pub(super) struct Book(Ledger);

    impl Book {
        pub(super) fn empty() -> Self {
            Book(Ledger::default())
        }
        /// A piece at `address` of `len` bytes (on 256) in `slot`, over the
        /// system bytes `[copy_at, copy_at + used)`, of `buffer_object`.
        pub(super) fn add(
            &mut self,
            address: u64,
            slot: u32,
            len: u64,
            copy_at: usize,
            used: usize,
            buffer_object: usize,
        ) {
            self.0.makings += 1;
            let making = self.0.makings;
            self.0.insert(
                address,
                Record {
                    making,
                    slot,
                    offset: address % LARGE,
                    size: len,
                    source: copy_at,
                    source_len: used,
                    owner: buffer_object,
                    bind: 0,
                    kind: super::super::Kind::Other,
                    gpu_owned: false,
                    ddr5_reclaimed: false,
                    upload_mark: 0,
                    dirty_refilled: false,
                    content_hash: 0,
                    chunks: None,
                    #[cfg(feature = "diagnostics")]
                    looked_up: false,
                },
            );
        }
        /// The start of the piece holding `address`.
        pub(super) fn at(&self, address: u64) -> Option<u64> {
            self.0.holding(address).map(|(a, _)| a)
        }
        /// Live pieces whose system bytes meet `[a, b)`, by address.
        pub(super) fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
            self.0.touching(a, b)
        }
        /// The piece of buffer object `object`.
        pub(super) fn of_object(&self, object: usize) -> Option<u64> {
            self.0.by_owner.get(&object).copied()
        }
        pub(super) fn release(&mut self, address: u64) {
            self.0.remove(address)
        }
        /// What waits for submissions: the submission number, and for units
        /// the slot, first unit and count (an own buffer's slot with
        /// `u32::MAX` units).
        pub(super) fn resting(&self) -> Vec<(u64, u32, u32, u32)> {
            self.0
                .waiting
                .iter()
                .map(|(n, w)| match w {
                    Waiting::Units {
                        slot, first, count, ..
                    } => (*n, *slot, *first, *count),
                    Waiting::Whole(slot) => (*n, *slot, u32::MAX, u32::MAX),
                })
                .collect()
        }
        /// The index by system bytes, as (block, addresses sorted).
        pub(super) fn index(&self) -> Vec<(usize, Vec<u64>)> {
            let mut v: Vec<(usize, Vec<u64>)> = self
                .0
                .by_block
                .iter()
                .map(|(k, a)| {
                    let mut a = a.clone();
                    a.sort_unstable();
                    (*k, a)
                })
                .collect();
            v.sort();
            v
        }
        /// The first run of `n` free slots, with `taken` the slots taken.
        pub(super) fn first_free(&mut self, taken: &[bool], n: u32) -> Option<u32> {
            open_run(taken, n)
        }
        /// Settles what has waited for finished submissions; the count of
        /// entries left waiting.
        pub(super) fn settle(&mut self) -> usize {
            drop(self.0.reclaim());
            self.0.waiting.len()
        }
    }

    /// The kind a piece is counted by, with the two classes set.
    pub(super) fn kind(placed: usize, vertex: usize, vtable: usize) -> u64 {
        super::super::classes(placed, vertex);
        super::super::kind_of(vtable) as u64
    }

    pub(super) fn reader_index(i: u32) -> u64 {
        use super::super::PieceReader::*;
        [
            Fill,
            Constants,
            RectExpand,
            VertexHeader,
            PackedIndices,
            ObjectMap,
        ][i as usize] as u64
    }

    pub(super) fn refused_index(i: u32) -> u64 {
        use super::super::RefusedWrite::*;
        [PostBuild, ListWrite, TitleCopy][i as usize] as u64
    }
}

#[test]
fn the_constants_are_as_they_were() {
    assert_eq!(api::LARGE, 256 << 20);
    assert_eq!(api::UNIT, 256);
    assert_eq!(api::UNITS, ((256u64 << 20) - (1 << 20)) as u32 / 256);
    for i in 0..6 {
        assert_eq!(api::reader_index(i), u64::from(i));
    }
    for i in 0..3 {
        assert_eq!(api::refused_index(i), u64::from(i));
    }
}

#[test]
fn the_free_units_take_first_fit_and_join_on_return() {
    let mut d = Digest::new();
    let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
    let mut free = api::Free::whole();
    let mut held: Vec<(u32, u32)> = Vec::new();
    for step in 0..20_000u64 {
        let give_back = !held.is_empty() && (dice.below(5) < 2 || step % 97 == 0);
        if give_back {
            let i = dice.below(held.len() as u64) as usize;
            let (first, n) = held.swap_remove(i);
            free.give(first, n);
            d.put(u64::from(first));
        } else {
            // Mostly small pieces, now and then a large one.
            let n = match dice.below(10) {
                0 => 1 + dice.below(200_000) as u32,
                1..=3 => 1 + dice.below(4096) as u32,
                _ => 1 + dice.below(64) as u32,
            };
            let got = free.take(n);
            d.maybe(got.map(u64::from));
            if let Some(first) = got {
                held.push((first, n));
            }
        }
        if step % 64 == 0 {
            for (a, n) in free.runs() {
                d.put(u64::from(a) << 32 | u64::from(n));
            }
        }
    }
    // Everything back: one run again.
    for (first, n) in held.drain(..) {
        free.give(first, n);
    }
    assert_eq!(free.runs(), vec![(0, api::UNITS)]);
    assert_eq!(d.0, 0xef63644b4d40c379, "free units digest");
}

#[test]
fn the_first_free_slots() {
    let mut d = Digest::new();
    let mut dice = Dice(0x2545_f491_4f6c_dd1d);
    let mut table = api::Book::empty();
    for _ in 0..4_000 {
        let len = 1 + dice.below(64) as usize;
        let density = dice.below(8);
        let taken: Vec<bool> = (0..len).map(|_| dice.below(8) < density).collect();
        let n = 1 + dice.below(6) as u32;
        d.maybe(table.first_free(&taken, n).map(u64::from));
    }
    assert_eq!(d.0, 0xef0c1041059555b5, "free slots digest");
}

/// A table of pieces over overlapping system bytes, looked up by address and
/// by system range, then released in a fixed order.
#[test]
fn pieces_are_found_by_address_and_by_system_bytes() {
    let mut d = Digest::new();
    let mut dice = Dice(0x1234_5678_9abc_def1);
    let mut table = api::Book::empty();
    let base = 0x40_0000_0000u64;
    let arena = 0x7000_0000usize;
    let mut live: Vec<u64> = Vec::new();
    let mut fill = [0u64; 4];
    for object in 0..600usize {
        let slot = dice.below(4) as u32;
        let used = match dice.below(6) {
            0 => 0,
            1 => 1 + dice.below(64) as usize,
            2 => 1 + dice.below(1 << 20) as usize,
            _ => 1 + dice.below(1 << 17) as usize,
        };
        let len = (used as u64).max(1).next_multiple_of(api::UNIT);
        let address = base + u64::from(slot) * api::LARGE + fill[slot as usize];
        fill[slot as usize] += len + api::UNIT * dice.below(4);
        // System copies land near each other so that many meet.
        let system = arena + dice.below(8 << 20) as usize;
        table.add(address, slot, len, system, used, 0x1000 + object * 16);
        live.push(address);
    }
    for _ in 0..6_000 {
        let probe = base + dice.below(4) * api::LARGE + dice.below(fill[0].max(1) + 4096);
        d.maybe(table.at(probe).map(|a| a - base));
        let a = arena + dice.below(9 << 20) as usize;
        let b = a + dice.below(1 << 18) as usize;
        let found = table.meeting(a, b);
        d.put(found.len() as u64);
        for f in found {
            d.put(f - base);
        }
    }
    for (block, addresses) in table.index() {
        d.put(block as u64);
        d.put(addresses.len() as u64);
    }
    // Release a third of them, in an order of the dice, and look again.
    for _ in 0..200u32 {
        let i = dice.below(live.len() as u64) as usize;
        let address = live.swap_remove(i);
        table.release(address);
        d.maybe(table.at(address).map(|a| a - base));
    }
    for object in 0..600usize {
        d.maybe(table.of_object(0x1000 + object * 16).map(|a| a - base));
    }
    for (block, addresses) in table.index() {
        d.put(block as u64);
        for address in addresses {
            d.put(address - base);
        }
    }
    // The submission number a rest waits for is the host's count, which
    // other tests move; only what rests is pinned.
    for (_, slot, first, count) in table.resting() {
        d.put(u64::from(slot) << 32 | u64::from(first));
        d.put(u64::from(count));
    }
    // A release of an address with no piece changes nothing.
    let before = table.resting().len();
    table.release(base + 3 * api::LARGE + (200 << 20));
    assert_eq!(table.resting().len(), before);
    // Settling never adds a rest (the counts it reads are moved by other
    // tests, so how many settle is not pinned).
    assert!(table.settle() <= before);
    assert_eq!(d.0, 0xd93ead84abaa1790, "table digest");
}

#[test]
fn a_piece_is_counted_by_its_objects_class() {
    let mut d = Digest::new();
    for (placed, vertex, vtable) in [
        (0, 0, 0),
        (0, 0, 5),
        (5, 0, 5),
        (5, 7, 7),
        (5, 7, 9),
        (5, 5, 5),
        (0, 7, 0),
        (7, 0, 0),
    ] {
        d.put(api::kind(placed, vertex, vtable));
    }
    api::kind(0, 0, 0);
    assert_eq!(d.0, 0xade837f691ca1e86, "kinds digest");
}
