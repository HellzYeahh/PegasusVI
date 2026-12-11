//! Generated interval cases for the two `outside` functions (the feed's and
//! the copies'), with a digest of every answer. The digests the pins compare
//! with were taken by running the code as it was before the rewrite over
//! these same cases, inverted and unsorted holes included.

pub(crate) struct Xs(pub(crate) u64);
impl Xs {
    pub(crate) fn next(&mut self) -> u64 {
        // Marsaglia's 13/7/17 shifts, applied to the state in place.
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
    pub(crate) fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}
pub(crate) struct Digest(u64, u64);
impl Digest {
    pub(crate) fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325, 0)
    }
    pub(crate) fn word(&mut self, v: usize) {
        for b in (v as u64).to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
    pub(crate) fn gaps(&mut self, gaps: impl IntoIterator<Item = (usize, usize)>) {
        self.1 += 1;
        let mut n = 0;
        for (a, b) in gaps {
            self.word(a);
            self.word(b);
            n += 1;
        }
        self.word(n);
    }
}
/// The feed's holes as the checker made them: up to 8, 10 % inverted, a
/// tenth of the cases near the top of the address space.
pub(crate) fn feed_holes(r: &mut Xs, high: bool) -> Vec<(usize, usize)> {
    let n = r.below(9) as usize;
    let base = if high { usize::MAX - 1000 } else { 0 };
    (0..n)
        .map(|_| {
            let a = base + r.below(if high { 900 } else { 400 }) as usize;
            let b = if r.chance(10) {
                a.saturating_sub(r.below(5) as usize)
            } else {
                a + r.below(60) as usize
            };
            (a, b)
        })
        .collect()
}
/// The cards' own ranges as `cards_own` keeps them.
pub(crate) fn feed_joined(raw: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut list: Vec<(usize, usize)> = raw.iter().copied().filter(|r| r.0 < r.1).collect();
    list.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (lo, hi) in list {
        if let Some(last) = out.last_mut().filter(|last| lo <= last.1) {
            last.1 = last.1.max(hi);
        } else {
            out.push((lo, hi));
        }
    }
    out
}
/// Runs `outside` over the checker's feed cases: 3 seeds of 20,000 steps,
/// four asks against the joined holes and one against the raw ones each.
pub(crate) fn feed_digest<G: IntoIterator<Item = (usize, usize)>>(
    outside: impl Fn(usize, usize, &[(usize, usize)]) -> G,
) -> (u64, u64) {
    let mut d = Digest::new();
    for seed in [
        0x9E37_79B9_7F4A_7C15u64,
        0xD1B5_4A32_D192_ED03,
        0x0123_4567_89AB_CDEF,
    ] {
        let mut r = Xs(seed);
        for _ in 0..20_000 {
            let high = r.chance(10);
            let raw = feed_holes(&mut r, high);
            let joined = feed_joined(&raw);
            for _ in 0..4 {
                let base = if high { usize::MAX - 1000 } else { 0 };
                let from = base + r.below(if high { 950 } else { 500 }) as usize;
                let to = if r.chance(5) {
                    from.saturating_sub(r.below(10) as usize)
                } else {
                    from.saturating_add(r.below(300) as usize)
                };
                d.gaps(outside(from, to, &joined));
            }
            let from = r.below(500) as usize;
            let to = from + r.below(300) as usize;
            d.gaps(outside(from, to, &raw));
        }
    }
    (d.0, d.1)
}
fn spread(r: &mut Xs, lo: usize, hi: usize, n: usize, inverted_pct: u64) -> Vec<(usize, usize)> {
    (0..n)
        .map(|_| {
            let a = lo + r.below((hi - lo) as u64 + 1) as usize;
            let b = lo + r.below((hi - lo) as u64 + 1) as usize;
            if r.chance(inverted_pct) {
                (a.max(b), a.min(b))
            } else {
                (a.min(b), a.max(b))
            }
        })
        .collect()
}
/// Runs `outside` over the checker's shadow cases: 5 seeds of 20,000 steps,
/// valid holes and holes 10 % inverted each.
pub(crate) fn shadow_digest(
    outside: impl Fn(usize, usize, Vec<(usize, usize)>) -> Vec<(usize, usize)>,
) -> (u64, u64) {
    let mut d = Digest::new();
    for seed in [1u64, 0xDEAD_BEEF, 42, 0x1234_5678_9ABC, 7] {
        let mut r = Xs(seed);
        for _ in 0..20_000 {
            let lo = r.below(1000) as usize;
            let hi = lo + r.below(1000) as usize;
            let n = r.below(8) as usize;
            let valid = spread(&mut r, lo.saturating_sub(100), hi + 100, n, 0);
            let mixed = spread(&mut r, lo.saturating_sub(100), hi + 100, n, 10);
            d.gaps(outside(lo, hi, valid));
            d.gaps(outside(lo, hi, mixed));
        }
    }
    (d.0, d.1)
}
