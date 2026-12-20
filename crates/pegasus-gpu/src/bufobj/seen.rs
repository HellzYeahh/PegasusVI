//! Diagnostics ledger of the buffer creations seen in the WC and coherent heaps.
//!
//! Records every `gbuf_create_resource` call targeting the write-combined or
//! coherent heaps along with its classification [`CreationVerdict`], call-stack chain,
//! and creation flags. Used by diagnostics tools (`crate::askwhy`, `crate::watch::calls`)
//! to attribute unregistered lookups ("misses") to their innermost enclosing creation.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use super::{BufferObject, LeftOut, OUT_WORDS, ObjectHeap, rings::chain_label};
use crate::writers::{self, CHAIN_DEPTH};

/// Call chain of the title code that made a creation.
type Chain = [u64; CHAIN_DEPTH];
/// Bind flags, memory flags and "inside a ring" of a creation, when known.
type CreationFlags = Option<(u16, u16, bool)>;

/// Outcome of classifying a buffer creation inside the WC or coherent heap.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CreationVerdict {
    InClass(ObjectHeap),
    Excluded(LeftOut),
    TextureObject,
    NotDecided,
}

/// Text for a registered creation, indexed by [`ObjectHeap`].
const REGISTERED_WORDS: [&str; 2] = ["registered (WC heap)", "registered (coherent heap)"];

/// Text for a verdict, prefixed with "borrowed, " for borrowed memory.
fn verdict_words(shown: CreationVerdict, lent: bool) -> String {
    let text = match shown {
        CreationVerdict::InClass(home) => REGISTERED_WORDS[home as usize],
        CreationVerdict::Excluded(cause) => OUT_WORDS[cause as usize],
        CreationVerdict::TextureObject => "unclassified (texture)",
        CreationVerdict::NotDecided => "unclassified (empty/undecided)",
    };
    let prefix = if lent { "borrowed, " } else { "" };
    format!("{prefix}{text}")
}

struct CreationEntry {
    byte_len: usize,
    lent: bool,
    class: CreationVerdict,
    call_stack: Chain,
    meta_flags: CreationFlags,
}

impl CreationEntry {
    /// Plain addition, as before: a creation reaching past `usize::MAX`
    /// overflows.
    fn end_from(&self, base: usize) -> usize {
        base + self.byte_len
    }
}

/// Diagnostic snapshot of a recorded buffer creation span.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Desc {
    pub(crate) base: usize,
    pub(crate) bytes: usize,
    pub(crate) loaned: bool,
    pub(crate) outcome: CreationVerdict,
    pub(crate) flags: CreationFlags,
    pub(crate) chain: Chain,
}

/// Grouping tuple identifying a class of creations independent of address/size.
pub(crate) type Kind = (bool, CreationVerdict, CreationFlags, Chain);

impl Desc {
    fn from_entry(base: usize, entry: &CreationEntry) -> Desc {
        Desc {
            base,
            bytes: entry.byte_len,
            loaned: entry.lent,
            outcome: entry.class,
            flags: entry.meta_flags,
            chain: entry.call_stack,
        }
    }

    fn end(&self) -> usize {
        self.base + self.bytes
    }

    pub(crate) fn creation_kind(&self) -> Kind {
        let Desc {
            loaned: lent,
            outcome: shown,
            flags: bits,
            chain: by,
            ..
        } = *self;
        (lent, shown, bits, by)
    }

    pub(crate) fn kind_words(of: &Kind) -> String {
        let (lent, shown, bits, by) = of;
        let flags_text = match *bits {
            None => String::from("flags=unavailable"),
            Some((bind, mem_flags, in_ring)) => {
                // Memory flags: CPU kind in bits 0-1, GPU kind in bits 3-4;
                // GPU kind bit 1 asks for readback.
                let cpu_kind = mem_flags & 0b11;
                let gpu_kind = (mem_flags >> 3) & 0b11;
                let rb_tag = [" [readback]", ""][usize::from(gpu_kind & 0b10 == 0)];
                let ring_tag = [" [ring]", ""][usize::from(!in_ring)];
                format!(
                    "bind={bind:#x} mem_flags={mem_flags:#x} (cpu={cpu_kind}, gpu={gpu_kind}{rb_tag}){ring_tag}"
                )
            }
        };
        let shown_text = verdict_words(*shown, *lent);
        format!("{flags_text}, {shown_text}, by {}", chain_label(by))
    }

    pub(crate) fn describe(&self) -> String {
        let Desc {
            base: at,
            bytes: size,
            ..
        } = *self;
        let kind_text = Desc::kind_words(&self.creation_kind());
        format!("{size}B @ {at:#x} ({kind_text})")
    }
}

const MAX_BACKTRACK: usize = 64;
const MAX_OUTSIDE_ROWS: usize = 4096;
const REPORT_TOP_ROWS: usize = 12;

type InsideMissKey = (CreationVerdict, bool, [u64; CHAIN_DEPTH]);
type OutsideMissKey = (usize, [u64; CHAIN_DEPTH]);

#[derive(Default)]
struct InsideMissStats {
    hits: u64,
    overrun_count: u64,
    max_overrun: usize,
    last_start: usize,
    last_len: usize,
}

struct OutsideMissStats {
    hits: u64,
    min_size: usize,
    max_size: usize,
}

/// Recorded creations by start and by the order they were seen in.
type Ledger = BTreeMap<(usize, u64), CreationEntry>;

/// The smallest recorded creation holding `addr`, among the
/// `MAX_BACKTRACK` that start nearest below it.
fn find_innermost(ledger: &Ledger, addr: usize) -> Option<Desc> {
    ledger
        .range(..=(addr, u64::MAX))
        .rev()
        .take(MAX_BACKTRACK)
        .filter(|&(&(lo, _), e)| addr < e.end_from(lo))
        .min_by_key(|&(_, e)| e.byte_len)
        .map(|(&(lo, _), e)| Desc::from_entry(lo, e))
}

// Each table has its own lock, and the order number is an atomic taken
// before the ledger's lock: a miss inside a creation never waits on one
// outside any, and neither waits on a creation being recorded.
static LEDGER: Mutex<Ledger> = Mutex::new(Ledger::new());
static ORDER: AtomicU64 = AtomicU64::new(0);
static INSIDE_MISSES: Mutex<Option<HashMap<InsideMissKey, InsideMissStats>>> = Mutex::new(None);
static OUTSIDE_MISSES: Mutex<Option<HashMap<OutsideMissKey, OutsideMissStats>>> = Mutex::new(None);
static MISS_TOTALS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn lock_ledger() -> std::sync::MutexGuard<'static, Ledger> {
    LEDGER.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Records an observed buffer creation at `[start, start + byte_len)`.
pub(crate) fn seen(
    base: usize,
    byte_len: usize,
    is_lent: bool,
    shown: CreationVerdict,
    object: Option<&BufferObject>,
) {
    if byte_len == 0 {
        return;
    }
    let entry = CreationEntry {
        byte_len,
        lent: is_lent,
        class: shown,
        call_stack: object.map_or_else(writers::caller_chain, |o| o.writer_chain()),
        meta_flags: crate::wcheap::creation_under_way(),
    };
    // The creation's own end saturates; the ends of recorded ones do not.
    let order = ORDER.fetch_add(1, Ordering::Relaxed);
    let limit = base.saturating_add(byte_len);

    let mut ledger = lock_ledger();

    // An owned creation replaces whatever was recorded over its bytes.
    if !is_lent {
        let below_limit = ledger.range(..(limit, 0)).rev().take(MAX_BACKTRACK);
        let stale: Vec<(usize, u64)> = below_limit
            .filter(|&(&(lo, _), e)| e.end_from(lo) > base)
            .map(|(&key, _)| key)
            .collect();
        for key in stale {
            ledger.remove(&key);
        }
    }
    ledger.insert((base, order), entry);
}

/// Returns the smallest recorded creation enclosing `addr`.
pub(crate) fn holding(addr: usize) -> Option<Desc> {
    find_innermost(&lock_ledger(), addr)
}

/// Count overlaps within the bounded search, keeping the last `limit` in ledger order.
pub(crate) fn meeting(from: usize, to: usize, limit: usize) -> (Vec<Desc>, usize) {
    let (mut kept, count) = overlaps(&lock_ledger(), from, to, limit);
    kept.reverse();
    (kept, count)
}

fn overlaps(ledger: &Ledger, from: usize, to: usize, limit: usize) -> (Vec<Desc>, usize) {
    let split = (from.min(to), 0);
    let starts_inside = ledger.range(split..(to, 0)).rev();
    // The budget counts candidates, including ones that end too early.
    let earlier = ledger
        .range(..split)
        .rev()
        .take(MAX_BACKTRACK)
        .filter(|&(&(base, _), entry)| entry.end_from(base) > from);
    let mut kept = Vec::new();
    let mut count = 0;
    for (&(base, _), entry) in starts_inside.chain(earlier) {
        if count < limit {
            kept.push(Desc::from_entry(base, entry));
        }
        count += 1;
    }
    (kept, count)
}

#[test]
fn overlap_budget_counts_misses_and_excludes_older_hits() {
    let mut ledger = Ledger::new();
    for base in 0..=MAX_BACKTRACK + 2 {
        ledger.insert(
            (base, 0),
            CreationEntry {
                byte_len: if base < 2 { 100 } else { 1 },
                lent: false,
                class: CreationVerdict::NotDecided,
                call_stack: [0; CHAIN_DEPTH],
                meta_flags: None,
            },
        );
    }
    let (kept, hits) = overlaps(&ledger, MAX_BACKTRACK + 1, MAX_BACKTRACK + 3, 1);
    assert_eq!(hits, 3);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].base, MAX_BACKTRACK + 2);
    assert_eq!(overlaps(&ledger, 4, 3, 0).1, 2);
}

/// Partitions `[from, to)` into maximal contiguous sub-spans labeled by their innermost creation.
pub(crate) fn pieces(lo: usize, hi: usize) -> Vec<(usize, usize, Option<Desc>)> {
    let (inside, _) = meeting(lo, hi, MAX_BACKTRACK);
    if inside.is_empty() {
        return Vec::from([(lo, hi, None)]);
    }

    // Every creation edge inside the span cuts it; each cut piece belongs to
    // the smallest creation covering it, and equal neighbours are joined.
    let mut cuts: Vec<usize> = [lo, hi].into_iter().collect();
    for d in &inside {
        cuts.extend([d.base, d.end()].map(|edge| edge.clamp(lo, hi)));
    }
    cuts.sort_unstable();
    cuts.dedup();

    let mut runs: Vec<(usize, usize, Option<Desc>)> = Vec::new();
    for edge in cuts.windows(2) {
        let [left, right] = [edge[0], edge[1]];
        let owner = inside
            .iter()
            .filter(|d| d.base <= left && right <= d.end())
            .min_by_key(|d| d.bytes)
            .copied();
        match runs.last_mut() {
            Some(last) if last.1 == left && last.2 == owner => last.1 = right,
            _ => runs.push((left, right, owner)),
        }
    }
    runs
}

/// Removes recorded creations anchored at `start` matching `borrowed`.
pub(crate) fn gone(base: usize, lent: bool) {
    let mut ledger = lock_ledger();
    let at_base = ledger.range((base, 0)..=(base, u64::MAX));
    let doomed: Vec<(usize, u64)> = at_base
        .filter(|(_, e)| e.lent == lent)
        .map(|(&key, _)| key)
        .collect();
    for key in doomed {
        ledger.remove(&key);
    }
}

/// Attributes an unregistered lookup `[addr, until)` to its enclosing creation or 64 KiB page.
pub(crate) fn missed(addr: usize, until: usize) {
    const INSIDE_ROW: usize = 0;
    const OUTSIDE_ROW: usize = 1;
    const NO_ROOM: usize = 2;
    let bump = |which: usize| MISS_TOTALS[which].fetch_add(1, Ordering::Relaxed);

    // Take the creation first so the ledger lock is not held below.
    let enclosing = find_innermost(&lock_ledger(), addr);
    let Some(desc) = enclosing else {
        // No creation holds the address: group by 64 KiB page and call chain.
        let size = until - addr;
        let key = (addr >> 16, writers::title_chain_within::<48>());
        let mut misses = OUTSIDE_MISSES.lock().unwrap_or_else(|p| p.into_inner());
        let pages = misses.get_or_insert_with(HashMap::new);
        let room = pages.len() < MAX_OUTSIDE_ROWS;
        let which = match pages.get_mut(&key) {
            Some(row) => {
                row.hits += 1;
                row.min_size = row.min_size.min(size);
                row.max_size = row.max_size.max(size);
                OUTSIDE_ROW
            }
            None if room => {
                let row = OutsideMissStats {
                    hits: 1,
                    min_size: size,
                    max_size: size,
                };
                pages.insert(key, row);
                OUTSIDE_ROW
            }
            None => NO_ROOM,
        };
        bump(which);
        return;
    };

    bump(INSIDE_ROW);
    let mut misses = INSIDE_MISSES.lock().unwrap_or_else(|p| p.into_inner());
    let rows = misses.get_or_insert_with(HashMap::new);
    let row = rows
        .entry((desc.outcome, desc.loaned, desc.chain))
        .or_insert_with(Default::default);
    row.hits += 1;
    let desc_end = desc.end();
    if until > desc_end {
        row.overrun_count += 1;
        row.max_overrun = row.max_overrun.max(until - desc_end);
    }
    row.last_start = desc.base;
    row.last_len = desc.bytes;
}

/// Joins `rows` with `glue`, or gives "none" when there are none.
fn joined_or_none(rows: &[String], glue: &str) -> String {
    if rows.is_empty() {
        String::from("none")
    } else {
        rows.join(glue)
    }
}

/// Emits diagnostics summaries of live recorded creations and attributed miss hotspots.
pub(crate) fn creation_report() {
    // Only the tally is made under the ledger's lock; ranking and text
    // come after it is released.
    let (live_count, per_class) = {
        let ledger = lock_ledger();
        // (verdict, borrowed) -> (creations, bytes)
        let mut per_class: HashMap<(CreationVerdict, bool), (u64, u64)> = HashMap::new();
        for entry in ledger.values() {
            let (creations, bytes) = per_class.entry((entry.class, entry.lent)).or_default();
            *creations += 1;
            *bytes += entry.byte_len as u64;
        }
        (ledger.len(), per_class)
    };
    let mut ranked: Vec<_> = per_class.into_iter().collect();
    ranked.sort_by_key(|&(_, (creations, _))| std::cmp::Reverse(creations));
    let verdict_summary: Vec<String> = ranked
        .into_iter()
        .map(|((shown, lent), (creations, bytes))| {
            let mb = bytes as f64 / 1e6;
            format!("{} {creations} ({mb:.1}MB)", verdict_words(shown, lent))
        })
        .collect();

    tracing::debug!(
        "  bufobj::seen live={live_count}: {}",
        joined_or_none(&verdict_summary, ", "),
    );

    // One table at a time, as the misses take them.
    let inside_lines: Vec<String> = {
        let rows = INSIDE_MISSES.lock().unwrap_or_else(|p| p.into_inner());
        let mut inside: Vec<_> = rows.iter().flatten().collect();
        inside.sort_by_key(|(_, row)| std::cmp::Reverse(row.hits));
        inside.truncate(REPORT_TOP_ROWS);
        inside
            .into_iter()
            .map(|((shown, lent, by), row)| {
                format!(
                    "{} misses ({} overrun max={}B): {}, {}B@{:#x} by {}",
                    row.hits,
                    row.overrun_count,
                    row.max_overrun,
                    verdict_words(*shown, *lent),
                    row.last_len,
                    row.last_start,
                    chain_label(by),
                )
            })
            .collect()
    };
    let outside_lines: Vec<String> = {
        let rows = OUTSIDE_MISSES.lock().unwrap_or_else(|p| p.into_inner());
        let mut outside: Vec<_> = rows.iter().flatten().collect();
        outside.sort_by_key(|(_, row)| std::cmp::Reverse(row.hits));
        outside.truncate(REPORT_TOP_ROWS);
        outside
            .into_iter()
            .map(|((page_number, by), row)| {
                format!(
                    "page {:#x}: {} misses ({}..{}B) by {}",
                    page_number << 16,
                    row.hits,
                    row.min_size,
                    row.max_size,
                    chain_label(by),
                )
            })
            .collect()
    };

    tracing::debug!(
        "  bufobj::seen misses: inside={}, outside={} (overflow={}) | top-inside: {}",
        MISS_TOTALS[0].load(Ordering::Relaxed),
        MISS_TOTALS[1].load(Ordering::Relaxed),
        MISS_TOTALS[2].load(Ordering::Relaxed),
        joined_or_none(&inside_lines, "; "),
    );
    tracing::debug!(
        "  bufobj::seen top-outside pages: {}",
        joined_or_none(&outside_lines, "; "),
    );
}
