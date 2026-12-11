//! Log lines: the reservations, what was counted in each per frame, the
//! memory the GPU owns, and the alias pool's layout on the card.

use super::notes::{REFUSALS, REFUSALS_SEEN, STALE};
use super::owned::OWNED;
use super::table::{EVENTS, Event, Labels, OUTSIDE, Tally, WHYS, table};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// The words for the reasons of [`super::ReadReason`], in its order.
const REASONS: [&str; WHYS] = [
    "first copy",
    "written since",
    "unwatched",
    "root view by size",
    "final range, copied once",
];

/// The console's labels in words.
pub(super) fn label_words(labels: Labels) -> String {
    let reach = [
        "reached by neither",
        "reached by the CPU only",
        "reached by the GPU only",
        "reached by both",
    ][(labels.flags & 3) as usize];
    const CPU: [(u32, &str); 3] = [
        (1, "CPU no access"),
        (2, "CPU read-only"),
        (4, "CPU read-write"),
    ];
    let cpu = CPU
        .iter()
        .find(|c| c.0 == labels.protect & 0xff)
        .map_or("CPU other", |c| c.1);
    // The console's bits from bit 10 up, one word each.
    const CONSOLE: [&str; 9] = [
        "write-combined",
        "GPU no access",
        "GPU read-only",
        "GPU read-write",
        "GPU execute",
        "GPU execute-read",
        "GPU execute-read-write",
        "GPU coherent",
        "GPU uncached",
    ];
    let mut text = format!("{reach}, {cpu}");
    for (bit, word) in CONSOLE.iter().enumerate() {
        if labels.protect >> (10 + bit) & 1 == 1 {
            text = text + ", " + word;
        }
    }
    text
}

/// The counts of one reservation per frame, taken (zeroed) from its tally.
struct PerFrame {
    events: [[f64; 2]; EVENTS],
    refresh_us: f64,
    ask_us: f64,
    written_back: f64,
    into_owned: f64,
    why: [f64; WHYS],
}

impl PerFrame {
    fn take(tally: &Tally, frames: f64) -> Self {
        let drain = |c: &std::sync::atomic::AtomicU64| c.swap(0, Relaxed) as f64 / frames;
        Self {
            events: std::array::from_fn(|e| {
                [drain(&tally.events[e][0]), drain(&tally.events[e][1])]
            }),
            refresh_us: drain(&tally.refresh_us),
            ask_us: drain(&tally.ask_us),
            written_back: drain(&tally.written_back),
            into_owned: drain(&tally.into_owned),
            why: std::array::from_fn(|w| drain(&tally.why[w])),
        }
    }

    fn count(&self, e: Event) -> f64 {
        self.events[e as usize][0]
    }

    fn mb(&self, e: Event) -> f64 {
        self.events[e as usize][1] / 1e6
    }

    fn anything(&self) -> bool {
        self.events
            .iter()
            .flatten()
            .chain(&self.why)
            .chain([
                &self.refresh_us,
                &self.ask_us,
                &self.written_back,
                &self.into_owned,
            ])
            .any(|&v| v > 0.0)
    }

    fn owned_side(&self) -> bool {
        [Event::SkippedRefresh, Event::NotCompared, Event::CardCopy]
            .iter()
            .any(|&e| self.events[e as usize].iter().any(|&v| v > 0.0))
            || self.into_owned > 0.0
    }
}

/// Bytes in decimal megabytes, as the log lines give them.
fn megabytes(count_of_bytes: u64) -> f64 {
    count_of_bytes as f64 / 1e6
}

/// Readers of stale bytes named in a line, the most bytes first.
const READERS_SAID: usize = 12;

/// Items for a log line, comma separated; "none" for no items.
fn listed(items: &[String]) -> String {
    match items {
        [] => String::from("none"),
        many => many.join(", "),
    }
}

/// How many reservations the last full listing showed.
static LISTED: AtomicUsize = AtomicUsize::new(0);

pub(super) fn log(frames: f64) {
    let table = table();
    if LISTED.swap(table.len(), Relaxed) != table.len() {
        tracing::debug!(
            "  reservations of the title: {} (an address counts for the smallest one holding it)",
            table.len()
        );
        let mut sorted: Vec<_> = table.iter().collect();
        sorted.sort_by_key(|r| (r.base, std::cmp::Reverse(r.len)));
        for r in sorted {
            let (l, lo, bytes) = (r.labels, r.base, r.len);
            tracing::debug!(
                "  reservation {lo:#x}+{bytes:#x}, {:.1} MB: type {:#x}, XMem flags {:#x}, protection {:#x}, {}",
                megabytes(bytes as u64),
                l.kind,
                l.flags,
                l.protect,
                label_words(l)
            );
        }
    }
    let mut rows: Vec<(String, PerFrame)> = table
        .iter()
        .map(|r| {
            let (l, lo, bytes) = (r.labels, r.base, r.len);
            let name = format!(
                "{lo:#x}+{bytes:#x} (flags {:#x}, protection {:#x}: {})",
                l.flags,
                l.protect,
                label_words(l)
            );
            (name, PerFrame::take(&r.tally, frames))
        })
        .collect();
    rows.push((
        "outside every reservation".to_owned(),
        PerFrame::take(&OUTSIDE, frames),
    ));
    rows.retain(|(_, p)| p.anything());
    rows.sort_by(|(_, a), (_, b)| {
        b.events[Event::AnyRead as usize][1].total_cmp(&a.events[Event::AnyRead as usize][1])
    });
    let total = |pick: &dyn Fn(&PerFrame) -> f64| rows.iter().map(|(_, p)| pick(p)).sum::<f64>();
    tracing::debug!(
        "  title memory per frame by reservation of the title: refreshes of buffers' host copies {:.0}, asking about \
         {:.1} MB, taking {:.1} ms; read into those copies {:.1} MB in {:.0} reads; read for any purpose {:.1} MB in \
         {:.0} reads; compared after submissions {:.1} MB in {:.0} ranges, {:.2} MB of it put back (bytes split at \
         reservation borders; a refresh's time and a compare's put-back bytes count where it begins)",
        total(&|p| p.count(Event::Refreshing)),
        total(&|p| p.mb(Event::Refreshing)),
        total(&|p| p.refresh_us) / 1e3,
        total(&|p| p.mb(Event::CopyRead)),
        total(&|p| p.count(Event::CopyRead)),
        total(&|p| p.mb(Event::AnyRead)),
        total(&|p| p.count(Event::AnyRead)),
        total(&|p| p.mb(Event::Compare)),
        total(&|p| p.count(Event::Compare)),
        total(&|p| p.written_back) / 1e6,
    );
    for (name, p) in &rows {
        tracing::debug!(
            "  reservation {name}: refreshes {:.0} asking about {:.1} MB in {:.1} ms; into copies {:.2} MB in {:.0} reads; \
             any purpose {:.2} MB in {:.0} reads; compared {:.2} MB in {:.0} ranges, {:.3} MB put back",
            p.count(Event::Refreshing),
            p.mb(Event::Refreshing),
            p.refresh_us / 1e3,
            p.mb(Event::CopyRead),
            p.count(Event::CopyRead),
            p.mb(Event::AnyRead),
            p.count(Event::AnyRead),
            p.mb(Event::Compare),
            p.count(Event::Compare),
            p.written_back / 1e6,
        );
        if p.mb(Event::CopyRead) > 0.0 || p.ask_us > 0.0 {
            let given: f64 = p.why.iter().sum();
            let reasons: Vec<String> = p
                .why
                .iter()
                .zip(REASONS)
                .filter(|(b, _)| **b > 0.0)
                .map(|(b, w)| format!("{w} {:.2} MB", b / 1e6))
                .collect();
            tracing::debug!(
                "    asking what was written took {:.1} ms; bytes read into copies by reason: {}; with no reason {:.2} MB",
                p.ask_us / 1e3,
                listed(&reasons),
                (p.events[Event::CopyRead as usize][1] - given).max(0.0) / 1e6,
            );
        }
        if p.owned_side() {
            tracing::debug!(
                "    the GPU's own memory: host-copy refreshes skipped {:.0} ({:.1} MB asked); shader-writable ranges \
                 not compared {:.0} ({:.1} MB); title copies done on the card {:.1} ({:.2} MB); written into its title \
                 memory by copies made there {:.3} MB",
                p.count(Event::SkippedRefresh),
                p.mb(Event::SkippedRefresh),
                p.count(Event::NotCompared),
                p.mb(Event::NotCompared),
                p.count(Event::CardCopy),
                p.mb(Event::CardCopy),
                p.into_owned / 1e6,
            );
        }
    }
    drop(table);
    log_owned(frames);
}

/// The memory the GPU owns, what went through title memory there, and the
/// stale reads.
fn log_owned(frames: f64) {
    let pool: Vec<String> = OWNED
        .book()
        .pool
        .iter()
        .map(|(&lo, &hi)| format!("{lo:#x}+{:#x}", hi - lo))
        .collect();
    let [copies, copy_bytes, windows] = crate::shadow::owned_copy_counts();
    let refusals: Vec<String> = REFUSALS_SEEN
        .iter()
        .zip(REFUSALS)
        .map(|(n, w)| (n.load(Relaxed), w))
        .filter(|&(n, _)| n > 0)
        .map(|(n, w)| format!("{n}: {w}"))
        .collect();
    let [taken, taken_bytes] = super::taken_totals();
    tracing::debug!(
        "  the GPU's own memory: alias pool ranges {} ({}); taken write-combined buffers {taken} ({:.1} MB); host \
         copies alive on the card {copies} ({:.1} MB), {windows} of them windows outside buffers; since the start: {}",
        pool.len(),
        pool.join(", "),
        megabytes(taken_bytes),
        megabytes(copy_bytes),
        if refusals.is_empty() {
            "nothing went through title memory".to_owned()
        } else {
            refusals.join("; ")
        },
    );
    let reads = STALE.reads.load(Relaxed);
    if taken == 0 && reads == 0 {
        return;
    }
    let (frame_reads, frame_bytes) = (
        STALE.frame_reads.swap(0, Relaxed),
        STALE.frame_bytes.swap(0, Relaxed),
    );
    let readers: Vec<String> = super::stale_reader_list()
        .into_iter()
        .take(READERS_SAID)
        .map(|(at, n, b)| format!("{at}: {n} reads {:.2} MB", b as f64 / 1e6))
        .collect();
    tracing::debug!(
        "  the GPU's own memory, stale bytes (title memory read inside taken buffers by readers with no way to the \
         card): {:.1} reads and {:.3} MB per frame; {reads} reads and {:.2} MB since the start; readers: {}",
        frame_reads as f64 / frames,
        frame_bytes as f64 / 1e6 / frames,
        STALE.bytes.load(Relaxed) as f64 / 1e6,
        listed(&readers),
    );
}

/// The reservation that holds `address` and is the smallest to, by base; 0
/// for none.
#[cfg(feature = "diagnostics")]
pub(super) fn base_of(address: usize) -> usize {
    super::table::holder(&table(), address).map_or(0, |r| r.base)
}

/// The smallest reservation at `base`, in words.
#[cfg(feature = "diagnostics")]
pub(super) fn describe(base: usize) -> String {
    let table = table();
    let Some(r) = table
        .iter()
        .filter(|one| one.base == base)
        .min_by_key(|one| one.len)
    else {
        return String::from("memory in no reservation");
    };
    let what = match (
        super::in_wc_heap(r.base, r.len),
        super::owned(r.base, r.len),
    ) {
        (true, _) => String::from("the write-combined heap"),
        (false, true) => String::from("the alias pool"),
        _ => format!(
            "flags {:#x}, protection {:#x}: {}",
            r.labels.flags,
            r.labels.protect,
            label_words(r.labels)
        ),
    };
    format!("reservation {:#x}+{:#x} ({what})", r.base, r.len)
}

/// Bytes of a 64 KiB page, the step of host copies on the card and of the
/// title's physical pages.
#[cfg(feature = "diagnostics")]
const PAGE: usize = 0x1_0000;

/// Ranges sorted by start, each with the furthest end of any range up to
/// it: what a page lies under can then be found by a binary search.
#[cfg(feature = "diagnostics")]
struct Cover(Vec<(usize, usize)>);

#[cfg(feature = "diagnostics")]
impl Cover {
    fn new(mut ranges: Vec<(usize, usize)>) -> Self {
        ranges.sort_unstable();
        let mut reach = 0;
        for r in &mut ranges {
            reach = reach.max(r.1);
            r.1 = reach;
        }
        Self(ranges)
    }

    /// Whether the page at `at` shares a byte with any range.
    fn over(&self, at: usize) -> bool {
        let before = self.0.partition_point(|r| r.0 < at + PAGE);
        before > 0 && self.0[before - 1].1 > at
    }
}

/// Numbers in order as runs: `3,5-9,12`.
#[cfg(feature = "diagnostics")]
fn runs(numbers: impl Iterator<Item = usize>) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for n in numbers {
        match spans.last_mut() {
            Some(last) if n == last.1 + 1 => last.1 = n,
            _ => spans.push((n, n)),
        }
    }
    spans
        .iter()
        .map(|&(a, b)| {
            if a == b {
                a.to_string()
            } else {
                format!("{a}-{b}")
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Logs what the alias pool holds on the card and in physical pages (see
/// [`super::log_pool`]).
#[cfg(feature = "diagnostics")]
pub(super) fn log_pool(texture_spans: &[(usize, usize, u64)], all: &[(usize, usize, u64, usize)]) {
    let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
    let pool = super::alias_pool_ranges();
    if pool.first().is_none() {
        tracing::debug!("alias pool memory: none of its reservations is alive");
        return;
    }
    let reserved: usize = pool.iter().map(|&(lo, hi)| hi - lo).sum();
    // Host copies of buffers and of windows in the pool, as `crate::shadow`
    // makes them on the card: [count, bytes] each, in 64 KiB steps.
    let (mut buffer_list, mut window_list) = (Vec::new(), Vec::new());
    let mut copies = [[0u64; 2]; 2];
    for &(lo, hi) in &pool {
        for (start, len, window) in crate::shadow::owned_in(lo as u64, hi as u64) {
            copies[usize::from(window)][0] += 1;
            copies[usize::from(window)][1] += len.next_multiple_of(PAGE as u64);
            let list = if window {
                &mut window_list
            } else {
                &mut buffer_list
            };
            list.push((start as usize, (start + len) as usize));
        }
    }
    let (on_card, in_title) = texture_spans
        .iter()
        .fold((0u64, 0u64), |(card, title), &(lo, hi, host)| {
            (card + host, title + (hi - lo) as u64)
        });
    let pages = match super::MAPPED_PAGES.get() {
        None => "physical pages unknown: pegasus_hle gave no way to ask".to_owned(),
        // Asked with no lock of ours held: `pegasus_hle` calls into this
        // crate under its own lock.
        Some(&ask) => {
            let mut mapped: Vec<(usize, [usize; 2])> = Vec::with_capacity(reserved / PAGE);
            if !pool.iter().all(|&(lo, hi)| ask(lo, hi, &mut mapped)) {
                "physical pages unknown this time: a mapping call held their table".to_owned()
            } else {
                if dump_asked() {
                    dump_pool(&mapped, all, &buffer_list);
                }
                let covers = [
                    Cover::new(buffer_list.clone()),
                    Cover::new(texture_spans.iter().map(|t| (t.0, t.1)).collect()),
                    Cover::new(window_list),
                ];
                page_words(&mapped, &covers, reserved / PAGE)
            }
        }
    };
    tracing::debug!(
        "alias pool memory: reserved {} ({:.1} MiB); host copies of buffers in it {} ({:.1} MiB), of windows outside \
         buffers {} ({:.1} MiB), of texture_spans {} ({:.1} MiB for {:.1} MiB of title memory); {pages}",
        listed(
            &pool
                .iter()
                .map(|&(lo, hi)| format!("{lo:#x}+{:#x}", hi - lo))
                .collect::<Vec<_>>()
        ),
        reserved as f64 / f64::from(1u32 << 20),
        copies[0][0],
        mib(copies[0][1]),
        copies[1][0],
        mib(copies[1][1]),
        texture_spans.len(),
        mib(on_card),
        mib(in_title),
    );
}

/// `PEGASUS_ALIAS_POOL_DUMP=1`: a line per resource of the pool with the
/// physical pages under it.
#[cfg(feature = "diagnostics")]
fn dump_asked() -> bool {
    static ASKED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        pegasus_core::env::var_os("PEGASUS_ALIAS_POOL_DUMP").is_some_and(|v| v == "1")
    });
    *ASKED
}

/// The dump: physical pages get numbers of the dump's own, in the order of
/// their names, and each resource's line lists the numbers under it.
#[cfg(feature = "diagnostics")]
fn dump_pool(
    mapped: &[(usize, [usize; 2])],
    all: &[(usize, usize, u64, usize)],
    buffers: &[(usize, usize)],
) {
    let mut names: Vec<[usize; 2]> = mapped.iter().map(|&(_, name)| name).collect();
    names.sort_unstable();
    names.dedup();
    let page_at: std::collections::BTreeMap<usize, usize> = mapped
        .iter()
        .map(|&(at, name)| (at, names.binary_search(&name).unwrap_or_default()))
        .collect();
    let line = |what: &str, lo: usize, hi: usize, host: u64| {
        let under = runs(page_at.range(lo & !(PAGE - 1)..hi).map(|(_, &n)| n));
        tracing::debug!(
            "alias pool dump: {what} at {lo:#x}, {} title bytes, {host} host bytes, pages {under}",
            hi - lo
        );
    };
    tracing::debug!(
        "alias pool dump: start; {} physical pages, {} textures, {} buffers",
        names.len(),
        all.len(),
        buffers.len()
    );
    for &(lo, hi, host, kind) in all {
        line(crate::resource::KINDS[kind], lo, hi, host);
    }
    for &(lo, hi) in buffers {
        line(
            "buffer",
            lo,
            hi,
            ((hi - lo) as u64).next_multiple_of(PAGE as u64),
        );
    }
    tracing::debug!("alias pool dump: end");
}

/// The physical pages under the pool in words: per address page, which
/// kinds of host copy (buffers', textures', windows') lie over it; per
/// physical page, how many address pages show it and the kinds over any.
#[cfg(feature = "diagnostics")]
fn page_words(shown: &[(usize, [usize; 2])], covers: &[Cover; 3], address_pages: usize) -> String {
    let mut per_kind = [0u64; 3];
    let mut bare = 0u64;
    let mut by_page = std::collections::HashMap::<[usize; 2], (u64, u8)>::new();
    for &(at, name) in shown {
        let mut kinds = 0u8;
        for (bit, cover) in covers.iter().enumerate() {
            if cover.over(at) {
                kinds |= 1 << bit;
                per_kind[bit] += 1;
            }
        }
        bare += u64::from(kinds == 0);
        let seen = by_page.entry(name).or_default();
        seen.0 += 1;
        seen.1 |= kinds;
    }
    let shown_twice: u64 = by_page.values().map(|p| p.0).filter(|&n| n > 1).sum();
    let most = by_page.values().fold(0, |top, p| top.max(p.0));
    let with = |test: fn(u8) -> bool| by_page.values().filter(|p| test(p.1)).count() as u64;
    let mib = |pages: u64| (pages * PAGE as u64) as f64 / f64::from(1u32 << 20);
    let (buffer, texture, either, window, none) = (
        with(|k| k & 1 != 0),
        with(|k| k & 2 != 0),
        with(|k| k & 3 != 0),
        with(|k| k & 4 != 0),
        with(|k| k == 0),
    );
    format!(
        "address pages shown {} ({:.1} MiB) of {address_pages}; distinct by_page pages {} ({:.1} MiB); address \
         pages showing a by_page page another address page of the pool shows too {shown_twice}, the most address \
         pages showing one by_page page {most}; distinct by_page pages with an address page under a buffer's host \
         copy {buffer} ({:.1} MiB), a texture's {texture} ({:.1} MiB), either {either} ({:.1} MiB), a window's \
         {window} ({:.1} MiB), under none at any address {none} ({:.1} MiB); address pages under a buffer's host copy \
         {}, a texture's {}, a window's {}, none {bare}",
        shown.len(),
        mib(shown.len() as u64),
        by_page.len(),
        mib(by_page.len() as u64),
        mib(buffer),
        mib(texture),
        mib(either),
        mib(window),
        mib(none),
        per_kind[0],
        per_kind[1],
        per_kind[2],
    )
}
