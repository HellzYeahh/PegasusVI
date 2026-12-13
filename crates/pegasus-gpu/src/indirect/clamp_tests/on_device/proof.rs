//! The clamp shader on a device over a large fixed set of inputs: once side
//! by side with a reference text read from a file, and once against digests
//! of its outputs recorded from that reference.
//!
//! Every job is one call of the module's own `dispatch` with constants and
//! addresses chosen here, so paths `record_clamp` never takes (a count
//! buffer, offsets, the check mode) are reached as well. All jobs share four
//! large mapped buffers (records, counts, written records, budget words),
//! each job in its own region, so one command list runs them all with no
//! barrier. Everything the shader may leave alone is filled with a pattern
//! first, and both written buffers are compared whole, so a word written
//! where the reference writes nothing shows up too.
//!
//! The inputs only hold cases whose result does not depend on the order in
//! which the groups of one dispatch reach the budget: a dispatch whose
//! budget runs out partway has at most 64 records (one group, charged in
//! lane order), and a dispatch of more groups either fits its budget whole
//! or meets one already spent. A dispatch written in parts with more than
//! one record uses a stride of 48 bytes, so its parts never overlap.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12CreateDevice,
    ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList,
};

use super::super::super::{IN_PARTS, SOURCE, build, dispatch};
use super::{Shared, run};

/// The budget of one list, in vertex instances or threads.
const FULL: u32 = 1 << 27;
/// Flag bits of the fifth constant: a count buffer, the check mode.
const COUNTED: u32 = 1;
const LOOK_ONLY: u32 = 8;
/// Budget words each job owns; the shader uses the first ten.
const BUDGET_SPAN: usize = 16;
/// Records of each batch of several groups made from random words.
const SEVERAL_GROUPS: u32 = 300;
/// Words between regions are left as filled, so stray writes show.
const GAP: usize = 8;

/// xorshift64, so every run builds the same jobs.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, bound: u32) -> u32 {
        (self.roll() % u64::from(bound)) as u32
    }
    fn word(&mut self) -> u32 {
        (self.roll() >> 21) as u32
    }
    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[(self.roll() % from.len() as u64) as usize]
    }
}

/// One dispatch of the clamp and its inputs.
struct Job {
    kind: u32,
    /// Bytes from one record to the next.
    stride: u32,
    records: u32,
    /// The fifth constant's flag bits.
    flags: u32,
    /// The count word, read with [`COUNTED`].
    count: u32,
    /// The sixth constant in the check mode (the program's tag).
    tag: u32,
    /// Words before the first record and before the count word.
    lead: u32,
    count_lead: u32,
    words: Vec<u32>,
    /// Budget words 0 to 9 before the run.
    budget: [u32; 10],
}

impl Job {
    fn new(kind: u32, stride: u32, flags: u32) -> Job {
        Job {
            kind,
            stride,
            records: 0,
            flags,
            count: 0,
            tag: 0,
            lead: 0,
            count_lead: 0,
            words: Vec::new(),
            budget: [0; 10],
        }
    }

    /// Adds a record: `head`, then words from `dice` up to the stride.
    fn push(&mut self, head: &[u32], dice: &mut Dice) {
        for at in 0..self.stride_words() {
            let word = head.get(at).copied().unwrap_or_else(|| dice.word());
            self.words.push(word);
        }
        self.records += 1;
    }

    /// Adds `copies` records that start with the same `head`.
    fn push_copies(&mut self, head: &[u32], copies: u32, dice: &mut Dice) {
        for _ in 0..copies {
            self.push(head, dice);
        }
    }

    fn stride_words(&self) -> usize {
        (self.stride / 4) as usize
    }

    /// Words of the written records the shader may reach, and a gap.
    fn out_words(&self) -> usize {
        let records = self.records as usize;
        let mut reach = records * self.stride_words();
        if self.flags & IN_PARTS != 0 && records > 0 {
            reach = reach.max((records - 1) * self.stride_words() + 12);
        }
        reach + GAP
    }
}

fn draw_strides(kind: u32) -> &'static [u32] {
    if kind == 0 {
        &[16, 20, 32]
    } else {
        &[20, 24, 32]
    }
}

/// Draws of one record each: every vertex count against every instance
/// count around its limit.
fn single_draws(into: &mut Vec<Job>, dice: &mut Dice) {
    let counts = [
        0u32,
        1,
        2,
        3,
        100,
        1000,
        65_535,
        65_536,
        (1 << 23) - 2,
        (1 << 23) - 1,
        1 << 23,
        (1 << 23) + 1,
        1 << 24,
        u32::MAX >> 1,
        u32::MAX,
    ];
    for kind in [0u32, 1] {
        for count in counts {
            let most = (1u32 << 26) / count.max(1);
            let instances = [
                0u32,
                1,
                2,
                most.wrapping_sub(1),
                most,
                most.wrapping_add(1),
                (1 << 26) - 1,
                1 << 26,
                (1 << 26) + 1,
                0x8000_0000,
                u32::MAX,
            ];
            for instances in instances {
                let stride = dice.pick(draw_strides(kind));
                let mut job = Job::new(kind, stride, dice.pick(&[0, IN_PARTS]));
                job.lead = dice.below(4);
                job.push(&[count, instances], dice);
                into.push(job);
            }
        }
    }
}

/// Dispatches and mesh dispatches of one record each: every combination of
/// group counts around each limit, whole and in parts.
fn single_groups(into: &mut Vec<Job>, dice: &mut Dice) {
    let sizes = [
        0u32,
        1,
        2,
        16,
        255,
        256,
        1024,
        1025,
        4096,
        65_535,
        65_536,
        131_070,
        262_140,
        262_141,
        u32::MAX,
    ];
    for kind in [2u32, 10] {
        for flags in [0, IN_PARTS] {
            for x in sizes {
                for y in sizes {
                    for z in sizes {
                        let stride = dice.pick(&[12, 12, 16, 24]);
                        let mut job = Job::new(kind, stride, flags);
                        job.lead = dice.below(3);
                        job.push(&[x, y, z], dice);
                        into.push(job);
                    }
                }
            }
        }
    }
}

/// Batches of 64 records of known cost, every fifth free, against budgets
/// that hold all of them, exactly all, one short, part, or none.
fn budget_batches(into: &mut Vec<Job>, dice: &mut Dice) {
    // (kind, stride, a record that costs `cost`, a free one, cost)
    let shapes: [(u32, u32, [u32; 3], [u32; 3], u32); 6] = [
        (0, 16, [1000, 1000, 0], [0, 5, 0], 1_000_000),
        (0, 20, [3, 7, 0], [1 << 24, 1, 0], 21),
        (1, 20, [2048, 300, 0], [5, 0, 0], 614_400),
        (2, 12, [100, 100, 1], [5, 5, 0], 640_000),
        (2, 16, [1, 1, 1], [0, 9, 9], 64),
        (10, 12, [1000, 1, 1], [7, 0, 1], 128_000),
    ];
    for (kind, stride, costly, free, cost) in shapes {
        let total = 51 * cost;
        let starts = [
            0,
            FULL - total,
            FULL - total + 1,
            FULL - total - 1,
            FULL - 20 * cost,
            FULL - 20 * cost + 1,
            FULL - 20 * cost - 1,
            FULL - cost,
            FULL - cost + 1,
            FULL - cost / 2,
            FULL - 1,
            FULL,
            FULL + 1,
            u32::MAX,
        ];
        for (index, start) in starts.into_iter().enumerate() {
            for flags in [0, COUNTED] {
                let mut job = Job::new(kind, stride, flags);
                job.lead = dice.below(5);
                job.count_lead = dice.below(5);
                job.count = dice.pick(&[0, 1, 17, 63, 64, 100]);
                job.budget[0] = start;
                if index % 3 == 1 {
                    job.budget[1] = 40_000;
                    job.budget[2] = 0xffff_ff00;
                    job.budget[5] = 0xffff_fff0;
                    job.budget[6] = 7;
                }
                for record in 0..64 {
                    let head = if record % 5 == 0 { free } else { costly };
                    job.push(&head, dice);
                }
                into.push(job);
            }
        }
    }
}

/// Batches of several groups bounded by a count buffer, which either fit
/// their budget whole or meet one already spent.
fn counted_batches(into: &mut Vec<Job>, dice: &mut Dice) {
    let shapes: [(u32, u32, [u32; 3]); 4] = [
        (0, 16, [10, 10, 0]),
        (1, 24, [3, 4, 0]),
        (2, 12, [2, 2, 2]),
        (10, 20, [3, 1, 1]),
    ];
    let counts = [0u32, 1, 63, 64, 65, 128, 199, 200, 201, u32::MAX];
    for (kind, stride, head) in shapes {
        for count in counts {
            for start in [0, FULL, 0xffff_fff0] {
                let mut job = Job::new(kind, stride, COUNTED);
                job.lead = dice.below(6);
                job.count_lead = dice.below(6);
                job.count = count;
                job.budget[0] = start;
                job.push_copies(&head, 200, dice);
                into.push(job);
            }
        }
    }
    // No records, and one.
    for records in [0u32, 1] {
        let mut job = Job::new(0, 16, COUNTED);
        job.count = 5;
        for _ in 0..records {
            job.push(&[4, 4], dice);
        }
        into.push(job);
    }
}

/// Dispatches written in parts, x across every boundary between parts.
fn in_parts(into: &mut Vec<Job>, dice: &mut Dice) {
    let xs = [
        0u32,
        1,
        65_534,
        65_535,
        65_536,
        131_069,
        131_070,
        131_071,
        196_604,
        196_605,
        196_606,
        262_139,
        262_140,
        262_141,
        300_000,
        u32::MAX,
    ];
    let mut heads = Vec::new();
    for x in xs {
        for y in [0u32, 1, 2] {
            for z in [0u32, 1, 2] {
                heads.push([x, y, z]);
            }
        }
    }
    for kind in [2u32, 10] {
        // One record per dispatch, as the layer records them.
        for head in &heads {
            let mut job = Job::new(kind, 12, IN_PARTS);
            job.push(head, dice);
            into.push(job);
        }
        // Many records, 48 bytes apart, sharing a budget.
        for flags in [IN_PARTS, IN_PARTS | COUNTED] {
            for chunk in heads.chunks(64) {
                let mut job = Job::new(kind, 48, flags);
                job.count = chunk.len() as u32 - dice.below(3);
                job.lead = dice.below(4);
                for head in chunk {
                    job.push(head, dice);
                }
                into.push(job);
            }
        }
    }
}

/// The check of one record run as made: each dimension at and past 65,535,
/// with the words it keeps already holding values.
fn checks(into: &mut Vec<Job>, dice: &mut Dice) {
    let sizes = [0u32, 1, 65_535, 65_536, u32::MAX];
    let kept: [[u32; 3]; 4] = [
        [0, 0, 0],
        [3, 70_000, 5],
        [u32::MAX, u32::MAX, u32::MAX],
        [0, 65_535, 0x8000_0000],
    ];
    for flags in [LOOK_ONLY, LOOK_ONLY | IN_PARTS] {
        for x in sizes {
            for y in sizes {
                for z in sizes {
                    let kind = dice.pick(&[2, 2, 0, 10]);
                    let mut job = Job::new(kind, 16, flags);
                    job.tag = dice.pick(&[0, 7, 0x1234_5678, u32::MAX]);
                    job.lead = dice.below(4);
                    let words = dice.pick(&kept);
                    job.budget[7..10].copy_from_slice(&words);
                    job.budget[0] = dice.pick(&[0, 12_345, FULL]);
                    job.push(&[x, y, z], dice);
                    into.push(job);
                }
            }
        }
    }
    // A check given many records still looks at the first alone.
    let mut job = Job::new(2, 12, LOOK_ONLY);
    job.tag = 99;
    job.push_copies(&[70_000, 1, 1], 100, dice);
    into.push(job);
}

/// A value for a record word: small, moderate, at a limit, or anything.
fn any_value(dice: &mut Dice) -> u32 {
    match dice.below(5) {
        0 => dice.below(17),
        1 => dice.below(70_000),
        2 => {
            let edge = dice.pick(&[
                1u32 << 23,
                1 << 26,
                65_535,
                65_536,
                1 << 20,
                262_140,
                1 << 24,
            ]);
            edge.wrapping_add(dice.below(5)).wrapping_sub(2)
        }
        3 => dice.below(300),
        _ => dice.word(),
    }
}

/// Random records from a fixed seed: one group per dispatch with any
/// budget, or several groups with a spent budget or costs that fit.
fn random(into: &mut Vec<Job>, dice: &mut Dice) {
    let mut made = 0u32;
    while made < 4000 {
        let records = 1 + dice.below(64);
        let kind = dice.pick(&[0, 1, 2, 10, 3, u32::MAX]);
        let least = match kind {
            0 => 4,
            1 => 5,
            _ => 3,
        };
        let flags = dice.pick(&[0, COUNTED, IN_PARTS, COUNTED | IN_PARTS]);
        let mut stride = (least + dice.below(4)) * 4;
        if flags & IN_PARTS != 0 && kind >= 2 && records > 1 && stride < 48 {
            stride = 48 + 4 * dice.below(3);
        }
        let mut job = Job::new(kind, stride, flags);
        job.lead = dice.below(8);
        job.count_lead = dice.below(8);
        job.count = match dice.below(4) {
            0 => dice.below(records + 3),
            1 => 0,
            2 => records,
            _ => u32::MAX,
        };
        job.budget[0] = match dice.below(7) {
            0 | 1 => 0,
            2 => dice.below(FULL),
            3 => FULL - dice.below(1 << 26),
            4 => FULL,
            5 => u32::MAX,
            _ => dice.word(),
        };
        if dice.below(4) == 0 {
            for word in [1, 2, 5, 6] {
                job.budget[word] = dice.word();
            }
        }
        for _ in 0..records {
            let head = [any_value(dice), any_value(dice), any_value(dice)];
            job.push(&head, dice);
        }
        made += records;
        into.push(job);
    }
    // Several groups: costs small enough that 300 records fit, then the
    // same with the budget spent.
    for round in 0..12u32 {
        let kind = [0u32, 1, 2, 10][round as usize % 4];
        let spent = round >= 8;
        let least = if kind == 1 { 5 } else { 4 };
        let mut job = Job::new(kind, least * 4, dice.pick(&[0, COUNTED]));
        job.count = 150 + dice.below(200);
        job.budget[0] = if spent {
            dice.pick(&[FULL, FULL + 3, u32::MAX])
        } else {
            0
        };
        for _ in 0..SEVERAL_GROUPS {
            let head = if spent {
                [any_value(dice), any_value(dice), any_value(dice)]
            } else if kind <= 1 {
                [dice.below(256), dice.below(256), 0]
            } else if kind == 2 {
                [dice.below(8), dice.below(8), dice.below(8)]
            } else {
                [dice.below(1000), dice.below(3), dice.below(3)]
            };
            job.push(&head, dice);
        }
        into.push(job);
    }
}

/// Every job, the same on every run.
fn plan() -> Vec<Job> {
    let mut dice = Dice(0x2545_f491_4f6c_dd1d);
    let mut all = Vec::new();
    single_draws(&mut all, &mut dice);
    single_groups(&mut all, &mut dice);
    budget_batches(&mut all, &mut dice);
    counted_batches(&mut all, &mut dice);
    in_parts(&mut all, &mut dice);
    checks(&mut all, &mut dice);
    random(&mut all, &mut dice);
    for job in &all {
        // Draws ignore the flag; the other kinds write 12 words a record.
        let overlapping =
            job.kind >= 2 && job.flags & IN_PARTS != 0 && job.records > 1 && job.stride < 48;
        assert!(!overlapping, "parts of neighbouring records would overlap");
    }
    all
}

/// Where each job's regions start, in words of each buffer.
#[derive(Clone, Copy)]
struct JobWords {
    records: usize,
    counts: usize,
    out: usize,
    budget: usize,
}

/// Where every job's regions start, and the words of each buffer.
fn layout(jobs: &[Job]) -> (Vec<JobWords>, [usize; 4]) {
    let align = |words: usize| words.div_ceil(16) * 16;
    let mut ends = [0usize; 4];
    let mut places = Vec::with_capacity(jobs.len());
    for job in jobs {
        places.push(JobWords {
            records: ends[0],
            counts: ends[1],
            out: ends[2],
            budget: ends[3],
        });
        let sizes = [
            job.lead as usize + job.words.len() + GAP,
            job.count_lead as usize + 1 + GAP,
            job.out_words(),
            BUDGET_SPAN,
        ];
        for (end, size) in ends.iter_mut().zip(sizes) {
            *end += align(size);
        }
    }
    (places, ends)
}

/// The word a buffer holds wherever no input was written.
fn filler(word: usize, salt: u32) -> u32 {
    (word as u32).wrapping_mul(0x9e37_79b9) ^ salt
}

/// What one run left in the two buffers the shader writes.
struct Outcome {
    out: Vec<u32>,
    budget: Vec<u32>,
}

fn device() -> ID3D12Device {
    let mut found: Option<ID3D12Device> = None;
    // SAFETY: device creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut found) }
        .expect("a D3D12 device on the default adapter");
    found.expect("D3D12 device")
}

fn filled(device: &ID3D12Device, words: usize, salt: u32) -> Shared {
    let shared = Shared::new(device, (words.max(1) * 4) as u64);
    for word in 0..words {
        shared.write(word, filler(word, salt));
    }
    shared
}

fn read_all(shared: &Shared, words: usize) -> Vec<u32> {
    (0..words).map(|word| shared.read(word)).collect()
}

/// Builds the clamp from `source` and runs every job through it.
fn execute(device: &ID3D12Device, source: &str, jobs: &[Job]) -> Outcome {
    let pso = build(device, source).expect("the clamp compiles and builds");
    let (places, ends) = layout(jobs);
    let records = filled(device, ends[0], 0x0dd0_0000);
    let counts = filled(device, ends[1], 0x0c0c_0000);
    let out = filled(device, ends[2], 0x5eed_0000);
    let budget = filled(device, ends[3], 0xb0d6_0000);
    for (job, place) in jobs.iter().zip(&places) {
        let first = place.records + job.lead as usize;
        for (at, &word) in job.words.iter().enumerate() {
            records.write(first + at, word);
        }
        counts.write(place.counts + job.count_lead as usize, job.count);
        for (at, &word) in job.budget.iter().enumerate() {
            budget.write(place.budget + at, word);
        }
    }
    // SAFETY: plain creation of a direct queue and list.
    let (queue, cmd) = unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("a direct queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("a command allocator");
        let cmd: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a command list");
        (queue, cmd)
    };
    let address = |shared: &Shared, word: usize| shared.gpu_address() + (word * 4) as u64;
    for (job, place) in jobs.iter().zip(&places) {
        let records_at = address(&records, place.records);
        // Without a count buffer the layer binds the records there.
        let count_at = if job.flags & COUNTED != 0 {
            address(&counts, place.counts)
        } else {
            records_at
        };
        let sixth = if job.flags & LOOK_ONLY != 0 {
            job.tag
        } else {
            job.count_lead * 4
        };
        let six = [
            job.kind,
            job.stride,
            job.records,
            job.lead * 4,
            job.flags,
            sixth,
        ];
        dispatch(
            &pso,
            &cmd,
            address(&budget, place.budget),
            [records_at, count_at, address(&out, place.out)],
            six,
            job.records,
        );
    }
    run(device, &queue, &cmd);
    Outcome {
        out: read_all(&out, ends[2]),
        budget: read_all(&budget, ends[3]),
    }
}

/// FNV-1a over the words' little-endian bytes.
fn digest(words: &[u32]) -> u64 {
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    for byte in words.iter().flat_map(|word| word.to_le_bytes()) {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0000_0100_0000_01b3);
    }
    state
}

/// Records, and budget regions, whose words differ between two runs.
fn differences(jobs: &[Job], a: &Outcome, b: &Outcome) -> (usize, usize, Vec<String>) {
    let (places, _) = layout(jobs);
    let mut records = 0;
    let mut budgets = 0;
    let mut shown = Vec::new();
    for (index, (job, place)) in jobs.iter().zip(&places).enumerate() {
        let span = place.out..place.out + job.out_words();
        let mut seen = std::collections::BTreeSet::new();
        for word in span.clone() {
            if a.out[word] != b.out[word] {
                let at = word - place.out;
                let record = (at / job.stride_words().max(1)).min(job.records.max(1) as usize - 1);
                if seen.insert(record) && shown.len() < 20 {
                    shown.push(format!(
                        "job {index} (kind {}, flags {}, {} records) record {record} word {at}: {:#x} vs {:#x}",
                        job.kind, job.flags, job.records, a.out[word], b.out[word]
                    ));
                }
            }
        }
        records += seen.len();
        let words = place.budget..place.budget + BUDGET_SPAN;
        if a.budget[words.clone()] != b.budget[words.clone()] {
            budgets += 1;
            if shown.len() < 20 {
                shown.push(format!(
                    "job {index} (kind {}, flags {}) budget words {:x?} vs {:x?}",
                    job.kind,
                    job.flags,
                    &a.budget[words.clone()],
                    &b.budget[words]
                ));
            }
        }
    }
    (records, budgets, shown)
}

/// Runs a candidate text and a reference text over the same inputs and
/// compares every word they write.
///
/// The reference is read from the file named by `PEGASUS_CLAMP_REFERENCE`;
/// without it the test says it was skipped and passes. The candidate is the
/// file named by `PEGASUS_CLAMP_CANDIDATE`, else the module's own shader.
/// The reference is run twice first, to show the inputs give one answer.
#[test]
#[ignore = "needs a D3D12 device and PEGASUS_CLAMP_REFERENCE"]
fn the_clamp_matches_a_reference_side_by_side() {
    let Some(reference_path) = std::env::var_os("PEGASUS_CLAMP_REFERENCE") else {
        eprintln!("skipped: PEGASUS_CLAMP_REFERENCE names no reference shader");
        return;
    };
    let reference = std::fs::read_to_string(&reference_path).expect("the reference shader");
    let candidate = match std::env::var_os("PEGASUS_CLAMP_CANDIDATE") {
        Some(path) => std::fs::read_to_string(path).expect("the candidate shader"),
        None => SOURCE.to_owned(),
    };
    let jobs = plan();
    let compared: u64 = jobs.iter().map(|job| u64::from(job.records)).sum();
    let device = device();
    let first = execute(&device, &reference, &jobs);
    let again = execute(&device, &reference, &jobs);
    assert!(
        first.out == again.out && first.budget == again.budget,
        "the reference gave two answers: the inputs depend on scheduling"
    );
    let tried = execute(&device, &candidate, &jobs);
    let (records, budgets, shown) = differences(&jobs, &first, &tried);
    eprintln!(
        "{} jobs, {compared} records compared: {records} records and {budgets} budget regions differ",
        jobs.len()
    );
    eprintln!(
        "reference digests: written records {:#018x}, budget words {:#018x}",
        digest(&first.out),
        digest(&first.budget)
    );
    for line in &shown {
        eprintln!("  {line}");
    }
    assert_eq!((records, budgets), (0, 0), "the candidate differs");
    assert!(first.out == tried.out && first.budget == tried.budget);
}

/// The module's shader over the same inputs as the side-by-side test, its
/// two written buffers folded into digests. The expected values were
/// printed by `the_clamp_matches_a_reference_side_by_side` with the shader
/// text of commit `ba065b5` as the reference (three runs, one answer), and
/// this test passed with that text as `SOURCE`. They keep that shader's
/// behaviour checkable after its text left the repository. A change to the
/// inputs in this file changes them too: record them again from that
/// commit's text.
#[test]
#[ignore = "needs a D3D12 device"]
fn the_clamp_writes_the_recorded_outputs() {
    let jobs = plan();
    let records: u64 = jobs.iter().map(|job| u64::from(job.records)).sum();
    let outcome = execute(&device(), SOURCE, &jobs);
    let found = (
        jobs.len(),
        records,
        digest(&outcome.out),
        digest(&outcome.budget),
    );
    assert_eq!(
        found,
        (14_821, 57_410, 0xd395_4c96_8329_1be8, 0x0e59_35e5_0c9f_db7a),
        "jobs, records, digests of the written records and the budget words"
    );
}
