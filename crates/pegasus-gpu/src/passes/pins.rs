//! Pins of the render-pass model, taken from the code before the rewrite.
//! One test drives a long fixed sequence of calls over a few lists through
//! the model and folds the lists' states and every counter into a 64-bit
//! FNV-1a digest read from the earlier code. One test, because the model's
//! counters are process-wide.
//!
//! The tests reach the module only through [`api`].

use std::ffi::c_void;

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
    use std::ffi::c_void;
    use std::sync::atomic::Ordering::Relaxed;

    use super::super as m;
    use m::{Ending, Suspension};

    /// Calls that end a pass, as the module counts them, in its order.
    pub(super) const ENDINGS: usize = m::ENDINGS;
    /// Calls that suspend a pass.
    pub(super) const SUSPENDINGS: usize = m::SUSPENSIONS;
    pub(super) const CLOSE: usize = Ending::Close as usize;
    pub(super) const TARGETS: usize = Ending::NewTargets as usize;

    const ALL_ENDINGS: [Ending; m::ENDINGS] = [
        Ending::TitleBarriers,
        Ending::TitleSync,
        Ending::OurClampAfter,
        Ending::OurCopyBefore,
        Ending::OurCopyBetween,
        Ending::OurCopyAfter,
        Ending::OurDump,
        Ending::UnmarkedBarrier,
        Ending::OurResourceBarrier,
        Ending::NewTargets,
        Ending::Dispatch,
        Ending::IndirectDispatch,
        Ending::Rays,
        Ending::ResourceCopy,
        Ending::Resolve,
        Ending::BoundClear,
        Ending::UavClear,
        Ending::Close,
    ];
    const ALL_SUSPENSIONS: [Suspension; m::SUSPENSIONS] = [
        Suspension::BufferCopy,
        Suspension::TextureCopy,
        Suspension::QueryBeginEnd,
        Suspension::QueryResolve,
        Suspension::ImmediateWrite,
        Suspension::StructureBuild,
    ];

    pub(super) fn note_draw(list: *mut c_void) {
        m::note_draw(list)
    }
    pub(super) fn end(list: *mut c_void, cause: usize) {
        let why = ALL_ENDINGS[cause];
        assert_eq!(why as usize, cause);
        m::end(list, why)
    }
    pub(super) fn suspend(list: *mut c_void, kind: usize) {
        let what = ALL_SUSPENSIONS[kind];
        assert_eq!(what as usize, kind);
        m::suspend(list, what)
    }
    pub(super) fn note_clear(list: *mut c_void, view: usize) {
        m::note_clear(list, view)
    }
    pub(super) fn reset_state(list: *mut c_void) {
        m::reset_state(list)
    }
    /// Binds `targets` (eight colour handles, then depth) as the target
    /// hook does once it has read them.
    pub(super) fn bind(list: *mut c_void, targets: [usize; 9]) {
        m::targets_set(list, targets)
    }
    /// The list's state: open, suspended, draws, what was recorded, targets.
    pub(super) fn state(list: *mut c_void) -> (bool, bool, u32, [u32; 3], [usize; 9]) {
        m::with(list, |p| {
            (p.in_pass, p.paused, p.pass_draws, p.recorded, p.bound)
        })
    }
    /// The cause the next barrier call of this thread is counted under, for
    /// a site number.
    pub(super) fn cause_of_site(site: usize) -> usize {
        m::by(site);
        m::NEXT_BARRIER.take().expect("a cause") as usize
    }
    /// Every counter, taken (left at zero).
    pub(super) fn take_counters() -> Vec<u64> {
        let mut all = Vec::new();
        for c in m::ENDED_BY
            .iter()
            .chain(&m::IDLE_BY)
            .chain(&m::SUSPENDED_BY)
            .chain(&m::PASS_SIZES)
        {
            all.push(c.swap(0, Relaxed));
        }
        for c in [
            &m::DRAWS_SEEN,
            &m::PASSES_BEGUN,
            &m::PASSES_REOPENED,
            &m::REPEATED_TARGETS,
        ] {
            all.push(c.swap(0, Relaxed));
        }
        all
    }
    pub(super) fn submitted(queue: usize, kind: u32, lists: &[usize]) {
        m::submitted(queue, kind, lists.iter().copied())
    }
    /// The submissions' sums, taken.
    pub(super) fn take_submitted() -> Vec<((usize, u32), [u64; 6])> {
        std::mem::take(&mut *m::PER_QUEUE.lock().unwrap())
    }
}

#[test]
fn the_pass_model_counts_as_before() {
    let mut d = Digest::new();
    let mut dice = Dice(0x0123_4567_89ab_cdef);
    // Lists far apart in memory, some sharing a lock stripe.
    let lists: Vec<*mut c_void> = (0..12usize)
        .map(|i| (0x7f00_0000_0000usize + i * 0x400 + (i % 3) * 0x40) as *mut c_void)
        .collect();
    api::take_counters();
    api::take_submitted();
    for i in 0..lists.len() {
        api::reset_state(lists[i]);
    }
    for step in 0..60_000u64 {
        let r = dice.roll();
        let list = lists[(r % lists.len() as u64) as usize];
        match (r >> 8) % 16 {
            0..=5 => api::note_draw(list),
            6..=8 => api::end(list, ((r >> 16) % api::ENDINGS as u64) as usize),
            9 | 10 => api::suspend(list, ((r >> 16) % api::SUSPENDINGS as u64) as usize),
            11 => api::note_clear(list, ((r >> 16) % 24) as usize),
            12 => {
                let mut handles = [0usize; 9];
                let n = ((r >> 16) % 4) as usize;
                for (k, t) in handles.iter_mut().take(n).enumerate() {
                    *t = ((r >> 20) % 6) as usize + k;
                }
                handles[8] = if (r >> 24) & 1 == 1 { 20 } else { 0 };
                api::bind(list, handles);
            }
            13 => {
                // As the close hook counts: the end, then the state cleared
                // but for what was recorded.
                api::end(list, api::CLOSE);
            }
            14 => api::reset_state(list),
            _ => {
                let picked: Vec<usize> = lists
                    .iter()
                    .filter(|_| dice.roll() & 1 == 1)
                    .map(|l| *l as usize)
                    .collect();
                api::submitted((r >> 16) as usize % 3, ((r >> 20) % 4) as u32, &picked);
            }
        }
        if step % 97 == 0 {
            let (open, suspended, draws, said, targets) = api::state(list);
            d.put(u64::from(open) | u64::from(suspended) << 1 | u64::from(draws) << 2);
            said.iter().for_each(|&s| d.put(u64::from(s)));
            targets.iter().for_each(|&t| d.put(t as u64));
        }
        if step % 1000 == 999 {
            api::take_counters().into_iter().for_each(|c| d.put(c));
        }
    }
    let mut sums = api::take_submitted();
    sums.sort();
    for ((queue, kind), n) in sums {
        d.put(queue as u64);
        d.put(u64::from(kind));
        n.iter().for_each(|&v| d.put(v));
    }
    for site in 0..64 {
        d.put(api::cause_of_site(site) as u64);
    }
    assert_eq!(api::TARGETS, 9);
    assert_eq!(d.0, 0xfcde_54cc_0731_8f77, "pass model digest");
}
