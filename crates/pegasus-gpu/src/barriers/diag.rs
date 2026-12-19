//! Diagnostics of the barriers: the ops-file lines of each call and wait,
//! what each host list's barriers said of its textures, and the counts of
//! the report.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use super::tables::{access, layout, sync};
use super::title::{Entries, Translation, groups};
use super::{GlobalBarrier, OwnWait};
use crate::host::HostList;

/// A diagnostics lock, taken even if a panic left it poisoned.
fn hold<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    match lock.lock() {
        Err(poisoned) => poisoned.into_inner(),
        Ok(open) => open,
    }
}

/// The name of one sync bit.
fn sync_bit(bit: u32) -> Option<&'static str> {
    Some(match bit {
        sync::ALL => "ALL",
        sync::DRAW => "DRAW",
        sync::INDEX_INPUT => "INDEX_INPUT",
        sync::VERTEX_SHADING => "VERTEX_SHADING",
        sync::PIXEL_SHADING => "PIXEL_SHADING",
        sync::DEPTH_STENCIL => "DEPTH_STENCIL",
        sync::RENDER_TARGET => "RENDER_TARGET",
        sync::COMPUTE_SHADING => "COMPUTE_SHADING",
        sync::RAYTRACING => "RAYTRACING",
        sync::COPY => "COPY",
        sync::RESOLVE => "RESOLVE",
        sync::EXECUTE_INDIRECT => "EXECUTE_INDIRECT",
        sync::ALL_SHADING => "ALL_SHADING",
        sync::NON_PIXEL_SHADING => "NON_PIXEL_SHADING",
        sync::RTAS_POSTBUILD => "EMIT_RTAS_POSTBUILD_INFO",
        sync::CLEAR_UAV => "CLEAR_UAV",
        sync::RTAS_BUILD => "BUILD_RTAS",
        sync::RTAS_COPY => "COPY_RTAS",
        sync::SPLIT => "SPLIT",
        _ => return None,
    })
}

/// The name of one access bit.
fn access_bit(bit: u32) -> Option<&'static str> {
    Some(match bit {
        access::VERTEX_BUFFER => "VERTEX_BUFFER",
        access::CONSTANT_BUFFER => "CONSTANT_BUFFER",
        access::INDEX_BUFFER => "INDEX_BUFFER",
        access::RENDER_TARGET => "RENDER_TARGET",
        access::UNORDERED_ACCESS => "UNORDERED_ACCESS",
        access::DEPTH_WRITE => "DEPTH_STENCIL_WRITE",
        access::DEPTH_READ => "DEPTH_STENCIL_READ",
        access::SHADER_RESOURCE => "SHADER_RESOURCE",
        access::STREAM_OUTPUT => "STREAM_OUTPUT",
        access::INDIRECT_ARGUMENT => "INDIRECT_ARGUMENT",
        access::COPY_DEST => "COPY_DEST",
        access::COPY_SOURCE => "COPY_SOURCE",
        access::RESOLVE_DEST => "RESOLVE_DEST",
        access::RESOLVE_SOURCE => "RESOLVE_SOURCE",
        access::RTAS_READ => "RTAS_READ",
        access::RTAS_WRITE => "RTAS_WRITE",
        access::SHADING_RATE => "SHADING_RATE_SOURCE",
        access::NO_ACCESS => "NO_ACCESS",
        _ => return None,
    })
}

/// `bits` spelled out, lowest bit first, joined by `|`; the bits with no
/// name together in hex at the end; `none` when no bit is set.
fn spelled(bits: u32, name: fn(u32) -> Option<&'static str>, none: &str) -> String {
    if bits == 0 {
        return none.to_owned();
    }
    let mut words = Vec::new();
    let mut nameless = 0;
    for shift in 0..32 {
        let bit = 1u32 << shift;
        if bits & bit == 0 {
            continue;
        }
        match name(bit) {
            Some(word) => words.push(word.to_owned()),
            None => nameless |= bit,
        }
    }
    if nameless != 0 {
        words.push(format!("{nameless:#x}"));
    }
    words.join("|")
}

impl super::GlobalBarrier {
    /// The barrier as an ops line writes it.
    pub(super) fn ops_text(&self) -> String {
        let s = [self.sync_before, self.sync_after].map(|v| spelled(v, sync_bit, "NONE"));
        let a = [self.access_before, self.access_after].map(|v| spelled(v, access_bit, "COMMON"));
        format!("sync {}>{} access {}>{}", s[0], s[1], a[0], a[1])
    }
}

/// A layout as an ops line writes it.
pub(super) fn layout_name(value: u32) -> String {
    if value == layout::UNDEFINED {
        "UNDEFINED".into()
    } else {
        format!("{value}")
    }
}

/// One group of a title call as the ops line writes it, an item per entry.
fn group_items(group: &super::title::Group, items: &mut Vec<String>) {
    match group.entries() {
        Entries::Broken => items.push(format!(
            "group of type {} with {} records: not read",
            group.kind, group.len
        )),
        Entries::Unknown => items.push(format!(
            "group of unknown type {} with {} records",
            group.kind, group.len
        )),
        Entries::Buffers(entries) => {
            for e in entries {
                let span = match (e.offset, e.bytes) {
                    (0, u64::MAX) => String::new(),
                    (offset, bytes) => format!(" range {offset:#x}+{bytes:#x}"),
                };
                items.push(format!(
                    "buffer {:#x}{span} {}",
                    e.object,
                    e.global().ops_text()
                ));
            }
        }
        Entries::Textures(entries) => {
            for e in entries {
                let [mip, mips, slice, slices, plane, planes] = e.range;
                let [from, to] = e.layouts.map(layout_name);
                items.push(format!(
                    "texture {:#x} sub {mip}+{mips} {slice}+{slices} plane {plane}+{planes} {} \
                     layout {from}>{to} flags {:#x}",
                    e.object,
                    e.global().ops_text(),
                    e.flags
                ));
            }
        }
    }
}

/// The ops line of title call `(count, at)` read into `call`: each entry
/// as the title gives it, then what is kept and what the host got
/// (`recorded`).
pub(super) fn describe(count: u32, at: *const u8, call: &Translation, recorded: &str) -> String {
    let mut items: Vec<String> = Vec::new();
    match groups(count, at) {
        Some(read) => read.iter().for_each(|group| group_items(group, &mut items)),
        None => items.push(format!("{count} groups at {at:?}: not read")),
    }
    let entries = if items.is_empty() {
        String::new()
    } else {
        format!(" {}", items.join("; "))
    };
    let mut extra = String::new();
    if call.widened > 0 {
        let widened = call.widened;
        extra +=
            &format!(" ({widened} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)");
    }
    if call.any_access > 0 {
        let fitted = call.any_access;
        extra += &format!(" ({fitted} given any access: pairs no global barrier takes)");
    }
    let [no_before, no_after] = call.skipped;
    let feeds = if call.orders_indirect {
        ", orders execute-indirect"
    } else {
        ""
    };
    format!(
        "title barriers:{entries} -> {} global, {} buffer{extra}, {} dropped (SyncBefore NONE {no_before}, \
         SyncAfter NONE {no_after}){feeds}; {recorded}",
        call.globals.len(),
        call.buffers.len(),
        no_before + no_after,
    )
}

/// A title call on `list`: its ops line, and what its entries said of
/// each texture, kept for the list ([`BarrierMarks::said`]).
pub(super) fn title_call(list: &HostList, count: u32, at: *const u8, call: &Translation) {
    list.note_op(|| {
        let outcome =
            if call.globals.is_empty() && call.buffers.is_empty() && call.textures.is_empty() {
                String::from("nothing recorded")
            } else {
                let entering = call.twin_copies.iter().filter(|c| c.entering).count();
                let leaving = call.twin_copies.len() - entering;
                format!(
                    "one Barrier call of {} global, {} buffer and {} texture barriers ({entering} twins given \
                     their depth textures, {leaving} depth textures their twins)",
                    call.globals.len(),
                    call.buffers.len(),
                    call.textures.len(),
                )
            };
        describe(count, at, call, &outcome)
    });
    if call.whole_named.is_empty() && call.range_named.is_empty() {
        return;
    }
    let mut marks = marks_of(list);
    let whole = call
        .whole_named
        .iter()
        .map(|&(object, left_in)| (object, Some(left_in)));
    // A texture named both whole and by a range counts as named by a
    // range: the call's order between the two is not kept.
    let ranged = call.range_named.iter().map(|&object| (object, None));
    marks.said.extend(whole.chain(ranged));
}

/// What the ops line calls wait `kind`, and the counter of its calls.
fn label_and_site(kind: OwnWait) -> (&'static str, usize) {
    match kind {
        OwnWait::AfterClamp => ("after a clamp", tallies::SITE_CLAMP_AFTER),
        OwnWait::AheadOfCopy => ("before a copy on the card", tallies::SITE_COPY_BEFORE),
        OwnWait::BetweenCopies => (
            "between the copies through a list buffer",
            tallies::SITE_COPY_BETWEEN,
        ),
        OwnWait::BehindCopy => ("after a copy on the card", tallies::SITE_COPY_AFTER),
        OwnWait::AheadOfDump => (
            "before the dump's copies of the draw above",
            tallies::SITE_DUMP,
        ),
    }
}

impl OwnWait {
    /// The counter of the barrier calls of this wait.
    pub(super) fn site(self) -> usize {
        label_and_site(self).1
    }
}

/// Wait `kind` with barrier `barrier` goes into `list`: its ops line (the
/// dump's keeps the number of the line before for what follows) and its
/// count.
pub(super) fn waited(list: &HostList, kind: OwnWait, barrier: &GlobalBarrier) {
    let (label, counter) = label_and_site(kind);
    let line = || format!("wait (ours, {label}): global {}", barrier.ops_text());
    let note = || list.note_op(line);
    if kind == OwnWait::AheadOfDump {
        // Not the dump draw's number for what follows.
        crate::capture::keep_last_op(note);
    } else {
        note();
    }
    recorded(list, counter);
}

/// A use of a title texture waiting for its list's submission to be
/// counted ([`used`]): the texture, the host state it needs, and where in
/// the code it is.
struct Waiting {
    texture: usize,
    needs: u32,
    code: (&'static str, u32),
}

/// What the barrier diagnostics keep per host list
/// (`crate::host::HostList::barrier_marks`), for the list numbered
/// `number` ([`HostList::id`]); started afresh when the number changes.
#[derive(Default)]
pub(crate) struct BarrierMarks {
    number: u64,
    /// The key of the targets of the list's last draw, and how many
    /// barrier calls came since ([`drawn`]).
    last_targets: u64,
    calls_since_draw: u32,
    /// Barrier calls of any kind in the list ([`recorded`],
    /// [`other_barrier`]), and the title's that order execute-indirect or
    /// are syncs 0x420 ([`title_ordered_indirect`]).
    all_calls: u64,
    indirect_orders: u64,
    /// Per texture the title's barriers in this list named, the layout the
    /// last left all of it in; `None` where the last named a range.
    said: HashMap<usize, Option<u32>>,
    /// Uses of textures no barrier of the list had named yet.
    waiting: Vec<Waiting>,
}

fn marks_of(list: &HostList) -> MutexGuard<'_, BarrierMarks> {
    let mut guard = list.barrier_marks();
    let number = list.id();
    if guard.number != number {
        *guard = BarrierMarks {
            number,
            ..BarrierMarks::default()
        };
    }
    guard
}

/// The host states a texture in layout `value` may be used in, as the
/// specification's layout access compatibility table has it and as the
/// host holds the title's layout ([`super::tables::host_layout`]). A layout
/// outside the table holds none.
pub(super) fn layout_holds(of_layout: u32) -> u32 {
    // Legacy state bits.
    const TARGET: u32 = 0x4;
    const UAV: u32 = 0x8;
    const DEPTH_W: u32 = 0x10;
    const DEPTH_R: u32 = 0x20;
    const SAMPLED: u32 = 0x40 | 0x80;
    const COPY_W: u32 = 0x400;
    const COPY_R: u32 = 0x800;
    const RESOLVE_W: u32 = 0x1000;
    const RESOLVE_R: u32 = 0x2000;
    let any = SAMPLED | COPY_W | COPY_R;
    match of_layout {
        // The displayed back buffer is in the common layout on the host.
        layout::COMMON | layout::DISPLAYED => any,
        // A shader-resource layout is GENERIC_READ on the host.
        layout::GENERIC_READ | layout::SHADER_RESOURCE | layout::COMPUTE_READ => SAMPLED | COPY_R,
        layout::DIRECT_COMMON | layout::COMPUTE_COMMON => any | UAV,
        layout::DIRECT_READ => SAMPLED | COPY_R | DEPTH_R | RESOLVE_R,
        layout::DIRECT_SHADER | layout::COMPUTE_SHADER => SAMPLED,
        layout::RENDER_TARGET => TARGET,
        layout::UNORDERED_ACCESS | layout::DIRECT_UNORDERED | layout::COMPUTE_UNORDERED => UAV,
        layout::DEPTH_WRITE => DEPTH_W | DEPTH_R,
        layout::DEPTH_READ => DEPTH_R,
        layout::COPY_SOURCE | layout::DIRECT_COPY_SOURCE | layout::COMPUTE_COPY_SOURCE => COPY_R,
        layout::COPY_DEST | layout::DIRECT_COPY_DEST | layout::COMPUTE_COPY_DEST => COPY_W,
        layout::RESOLVE_SOURCE => RESOLVE_R,
        layout::RESOLVE_DEST => RESOLVE_W,
        _ => 0,
    }
}

/// A command of the title's in `list` uses title texture `texture` in a
/// way that needs host state `needs` (the legacy state of the use), at
/// `caller` in the code. Counted by what the title's own barriers said of
/// the texture ([`tallies::Moved`]): the layer moves no layout for the use,
/// so the title's must hold it. By the list's own barriers if one named
/// the texture yet; else when the list is submitted ([`submitted`]), by
/// the lists submitted before it, since the title states a list's first
/// use of a texture in a list of its own submitted ahead of it
/// (as `gctx_barrier_record_transition` does for first uses).
pub(crate) fn used(
    list: &HostList,
    texture: usize,
    needs: u32,
    caller: &'static std::panic::Location<'static>,
) {
    let place = (caller.file(), caller.line());
    let mut marks = marks_of(list);
    let Some(&said) = marks.said.get(&texture) else {
        marks.waiting.push(Waiting {
            texture,
            needs,
            code: place,
        });
        return;
    };
    drop(marks);
    count_move(said, needs, place, tallies::IN_THE_LIST);
}

/// `list` is submitted, in the title's order: its waiting uses are counted
/// by what the lists before it said, and what its own barriers said is
/// kept for the lists after it ([`tallies::SUBMITTED_SAID`]).
pub(crate) fn submitted(sent: &HostList) {
    let (waiting, said) = {
        let mut marks = marks_of(sent);
        let said: Vec<(usize, Option<u32>)> = marks.said.iter().map(|(&t, &l)| (t, l)).collect();
        (std::mem::take(&mut marks.waiting), said)
    };
    if waiting.is_empty() && said.is_empty() {
        return;
    }
    let before: Vec<Option<Option<u32>>> = {
        let mut named = hold(&tallies::SUBMITTED_SAID);
        let named = named.get_or_insert_with(HashMap::new);
        let before = waiting
            .iter()
            .map(|w| named.get(&w.texture).copied())
            .collect();
        named.extend(said);
        before
    };
    for (w, before) in waiting.iter().zip(before) {
        match before {
            Some(said) => count_move(said, w.needs, w.code, tallies::IN_EARLIER_LISTS),
            None => count_move(None, w.needs, w.code, [tallies::Moved::Never; 3]),
        }
    }
}

/// Counts one use at `place` ([`tallies::MOVED`]) as the first of `classes`
/// when `said` (the layout the title left the whole texture in) holds host
/// state `needs`, the second when it does not, the third when the title
/// named a range (`said` is `None`).
pub(super) fn count_move(
    said: Option<u32>,
    needs: u32,
    place: (&'static str, u32),
    classes: [tallies::Moved; 3],
) {
    let [holding, other, ranged] = classes;
    let counted_as = match said {
        None => ranged,
        // The common state is no bit, and only the common layouts hold it.
        Some(left_in) if needs == 0 => {
            if left_in == layout::COMMON || left_in == layout::DIRECT_COMMON {
                holding
            } else {
                tallies::moved_elsewhere(left_in, needs);
                other
            }
        }
        Some(left_in) if layout_holds(left_in) & needs == needs => holding,
        Some(left_in) => {
            tallies::moved_elsewhere(left_in, needs);
            other
        }
    };
    let mut moved = hold(&tallies::MOVED);
    moved
        .get_or_insert_with(HashMap::new)
        .entry(place)
        .or_insert([0; 7])[counted_as as usize] += 1;
}

/// A host barrier call of counter `counter` went into `list`.
pub(crate) fn recorded(list: &HostList, counter: usize) {
    tallies::add(counter, 1);
    let mut marks = marks_of(list);
    marks.calls_since_draw += 1;
    marks.all_calls += 1;
}

/// A barrier call of no counted site went into `list` (the title's legacy
/// barriers): for [`epochs`] only.
pub(crate) fn other_barrier(into: &HostList) {
    marks_of(into).all_calls += 1;
}

/// A title barrier call ordering execute-indirect behind it, or a sync
/// 0x420, went into `list`: for [`epochs`].
pub(crate) fn title_ordered_indirect(into: &HostList) {
    marks_of(into).indirect_orders += 1;
}

/// The barrier calls of any kind in `list` so far, and the title's calls
/// ordering execute-indirect: what `crate::draw::State`'s count of
/// unordered views compares against.
pub(crate) fn epochs(of: &HostList) -> (u64, u64) {
    let marks = marks_of(of);
    (marks.all_calls, marks.indirect_orders)
}

/// A draw into the target set keyed `key` goes into `list`: the barrier
/// calls since the list's last draw into the same set are counted (each
/// may end a render pass the draws could have shared).
pub(crate) fn drawn(list: &HostList, key: u64) {
    let mut marks = marks_of(list);
    let since = std::mem::take(&mut marks.calls_since_draw);
    if std::mem::replace(&mut marks.last_targets, key) == key {
        tallies::add(tallies::BETWEEN_DRAWS, u64::from(since));
    }
}

/// How the host orders the record an indirect execution of the title's
/// reads.
pub(crate) enum IndirectOrder {
    /// Not clamped, the record in an unordered access range bound earlier
    /// in its host list; true when a title barrier ordering
    /// execute-indirect came after the last such bind.
    BoundEarlier(bool),
    /// Not clamped, the record bound as a UAV nowhere earlier in its list
    /// (written in another list, or not by a shader).
    BoundNowhere,
    /// Clamped: the clamp reads the record in a shader.
    ReadByClamp,
}

/// An indirect execution of the title's record, the `first` of its list.
pub(crate) fn execution(how: IndirectOrder, first: bool) {
    tallies::add(how.counter(), 1);
    tallies::add(tallies::INDIRECT_FIRST, u64::from(first));
}

impl IndirectOrder {
    fn counter(&self) -> usize {
        match *self {
            Self::BoundEarlier(true) => tallies::INDIRECT_BOUND_ORDERED,
            Self::BoundEarlier(false) => tallies::INDIRECT_BOUND_OPEN,
            Self::BoundNowhere => tallies::INDIRECT_ELSEWHERE,
            Self::ReadByClamp => tallies::INDIRECT_CLAMPED,
        }
    }
}

/// A command binds an unordered access view that a command which may store
/// bound earlier in its host list, with no barrier call between
/// (`indirect`: the command is an indirect execution).
pub(crate) fn unordered(by_indirect: bool) {
    let counter = if by_indirect {
        tallies::UNORDERED_INDIRECT
    } else {
        tallies::UNORDERED_OTHER
    };
    tallies::add(counter, 1);
}

/// A pipeline sync of the title's, counted and noted: vt+0x418 (`cache`: a
/// cache write-back or invalidate) or vt+0x420 (a wait for earlier work).
pub(crate) fn sync_seen(into: &HostList, caches: bool, flags: u32, control: u32, outcome: &str) {
    let (counter, kind) = if caches {
        (tallies::SYNC_418, "0x418 (caches)")
    } else {
        (tallies::SYNC_420, "0x420 (wait for earlier work)")
    };
    tallies::add(counter, 1);
    into.note_op(|| {
        format!("pipeline sync {kind} flags {flags:#x} control {control:#x}: {outcome}")
    });
}

pub(crate) mod tallies {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, MutexGuard};

    use super::super::GlobalBarrier;
    use super::super::title::{BufferEntry, TextureEntry, Translation};
    use super::hold;

    /// The counters, by place in [`COUNTS`].
    #[derive(Clone, Copy)]
    enum Counter {
        Calls,
        BufferEntries,
        TextureEntries,
        Passed,
        SkippedBefore,
        SkippedAfter,
        EmptyCalls,
        UnknownGroups,
        UnknownValues,
        CallsOrderingIndirect,
        IndirectFirst,
        IndirectBoundOrdered,
        IndirectBoundOpen,
        IndirectElsewhere,
        IndirectClamped,
        SiteTitle,
        SiteCopyBefore,
        SiteCopyBetween,
        SiteCopyAfter,
        SiteDump,
        SiteSync,
        BetweenDraws,
        Sync418,
        Sync420,
        SiteClampAfter,
        UnorderedIndirect,
        UnorderedOther,
        AnyAccess,
        TexturesPassed,
        TexturesRefused,
        Brackets,
        TwinsIn,
        TwinsOut,
        TwinsNot,
        Len,
    }

    pub(crate) const CALLS: usize = Counter::Calls as usize;
    pub(crate) const BUFFER_ENTRIES: usize = Counter::BufferEntries as usize;
    pub(crate) const TEXTURE_ENTRIES: usize = Counter::TextureEntries as usize;
    pub(crate) const PASSED: usize = Counter::Passed as usize;
    pub(crate) const DROPPED_BEFORE: usize = Counter::SkippedBefore as usize;
    pub(crate) const DROPPED_AFTER: usize = Counter::SkippedAfter as usize;
    pub(crate) const EMPTY_CALLS: usize = Counter::EmptyCalls as usize;
    pub(crate) const UNKNOWN_GROUPS: usize = Counter::UnknownGroups as usize;
    pub(crate) const UNKNOWN_VALUES: usize = Counter::UnknownValues as usize;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = Counter::CallsOrderingIndirect as usize;
    pub(crate) const INDIRECT_FIRST: usize = Counter::IndirectFirst as usize;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = Counter::IndirectBoundOrdered as usize;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = Counter::IndirectBoundOpen as usize;
    pub(crate) const INDIRECT_ELSEWHERE: usize = Counter::IndirectElsewhere as usize;
    pub(crate) const INDIRECT_CLAMPED: usize = Counter::IndirectClamped as usize;
    pub(crate) const SITE_TITLE: usize = Counter::SiteTitle as usize;
    pub(crate) const SITE_COPY_BEFORE: usize = Counter::SiteCopyBefore as usize;
    pub(crate) const SITE_COPY_BETWEEN: usize = Counter::SiteCopyBetween as usize;
    pub(crate) const SITE_COPY_AFTER: usize = Counter::SiteCopyAfter as usize;
    pub(crate) const SITE_DUMP: usize = Counter::SiteDump as usize;
    pub(crate) const SITE_PIPELINE_SYNC: usize = Counter::SiteSync as usize;
    pub(crate) const BETWEEN_DRAWS: usize = Counter::BetweenDraws as usize;
    pub(crate) const SYNC_418: usize = Counter::Sync418 as usize;
    pub(crate) const SYNC_420: usize = Counter::Sync420 as usize;
    pub(crate) const SITE_CLAMP_AFTER: usize = Counter::SiteClampAfter as usize;
    pub(crate) const UNORDERED_INDIRECT: usize = Counter::UnorderedIndirect as usize;
    pub(crate) const UNORDERED_OTHER: usize = Counter::UnorderedOther as usize;
    pub(crate) const ANY_ACCESS: usize = Counter::AnyAccess as usize;
    pub(crate) const TEXTURES_PASSED: usize = Counter::TexturesPassed as usize;
    pub(crate) const TEXTURES_REFUSED: usize = Counter::TexturesRefused as usize;
    pub(crate) const BRACKETS: usize = Counter::Brackets as usize;
    pub(crate) const TWINS_IN: usize = Counter::TwinsIn as usize;
    pub(crate) const TWINS_OUT: usize = Counter::TwinsOut as usize;
    pub(crate) const TWINS_NOT: usize = Counter::TwinsNot as usize;

    static COUNTS: [AtomicU64; Counter::Len as usize] =
        [const { AtomicU64::new(0) }; Counter::Len as usize];

    pub(crate) fn add(counter: usize, n: u64) {
        COUNTS[counter].fetch_add(n, Relaxed);
    }

    /// A group (or a whole call) that could not be read was made a full
    /// barrier.
    pub(in super::super) fn group_unread() {
        add(UNKNOWN_GROUPS, 1);
    }

    /// Per title entry read, kept or not: how often each set of four values
    /// came, and how often each buffer object was named.
    #[derive(Default)]
    pub(crate) struct Seen {
        values: HashMap<GlobalBarrier, u64>,
        buffers: HashMap<usize, u64>,
    }
    static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

    /// The tallies of entries, held for the whole of a call's reading.
    pub(in super::super) struct Tally(MutexGuard<'static, Option<Seen>>);

    impl Tally {
        pub(in super::super) fn lock() -> Self {
            Tally(hold(&SEEN))
        }
        fn seen(&mut self) -> &mut Seen {
            self.0.get_or_insert_with(Seen::default)
        }
        pub(in super::super) fn buffer(&mut self, entry: &BufferEntry) {
            let seen = self.seen();
            *seen.values.entry(entry.global()).or_default() += 1;
            *seen.buffers.entry(entry.object).or_default() += 1;
        }
        pub(in super::super) fn texture(&mut self, entry: &TextureEntry) {
            *self.seen().values.entry(entry.global()).or_default() += 1;
        }
    }

    /// A title call is read: what it became, counted.
    pub(in super::super) fn call_read(call: &Translation) {
        let nothing =
            call.globals.is_empty() && call.buffers.is_empty() && call.textures.is_empty();
        for (counter, n) in [
            (PASSED, call.globals.len() as u64),
            (DROPPED_BEFORE, u64::from(call.skipped[0])),
            (DROPPED_AFTER, u64::from(call.skipped[1])),
            (CALLS, 1),
            (TEXTURES_PASSED, call.textures.len() as u64),
            (TEXTURES_REFUSED, u64::from(call.refused)),
            (EMPTY_CALLS, u64::from(nothing)),
            (CALLS_ORDERING_INDIRECT, u64::from(call.orders_indirect)),
        ] {
            add(counter, n);
        }
    }

    /// Of a title texture a title command uses, what the title's barriers
    /// said (`super::used`): the last one in the same list left
    /// the whole texture in a layout that holds the use, in one that does
    /// not, or named a range of it; with none in the list yet, the same
    /// three of the lists submitted before it (`super::submitted`); or no
    /// barrier submitted before named the texture.
    #[derive(Clone, Copy)]
    pub(in super::super) enum Moved {
        Stated,
        Other,
        Ranged,
        EarlierStated,
        EarlierOther,
        EarlierRanged,
        Never,
    }
    pub(super) const IN_THE_LIST: [Moved; 3] = [Moved::Stated, Moved::Other, Moved::Ranged];
    pub(super) const IN_EARLIER_LISTS: [Moved; 3] = [
        Moved::EarlierStated,
        Moved::EarlierOther,
        Moved::EarlierRanged,
    ];

    /// The uses by place in the code, by [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> =
        Mutex::new(None);
    /// The uses whose title layout does not hold them, by that layout and
    /// the host state the use needs.
    static ELSEWHERE: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// Per texture a title barrier named in a list submitted so far, the
    /// layout the last one left all of it in (`None`: it named a range).
    /// Keyed by the object's address, so an object made again at an address
    /// inherits what was said of the one before.
    pub(crate) static SUBMITTED_SAID: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    pub(super) fn moved_elsewhere(left_in: u32, needs: u32) {
        *hold(&ELSEWHERE)
            .get_or_insert_with(HashMap::new)
            .entry((left_in, needs))
            .or_default() += 1;
    }

    /// A map's entries, the most frequent first.
    fn by_count<K>(map: HashMap<K, u64>) -> Vec<(K, u64)> {
        let mut entries: Vec<(K, u64)> = map.into_iter().collect();
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        entries
    }

    /// The barrier lines of the diagnostics report, as rates over `frames_seen`.
    pub(crate) fn report(frames_seen: f64) {
        let rates: Vec<f64> = COUNTS
            .iter()
            .map(|n| n.swap(0, Relaxed) as f64 / frames_seen)
            .collect();
        let per = |n: u64| n as f64 / frames_seen;
        // A list of labelled counters, as "label 1.2, label 3.4".
        let line = |parts: &[(&str, usize)]| -> String {
            let parts: Vec<String> = parts
                .iter()
                .map(|&(label, c)| format!("{label} {:.1}", rates[c]))
                .collect();
            parts.join(", ")
        };
        let seen = hold(&SEEN).take().unwrap_or_default();
        let buffers = by_count(seen.buffers);
        let busiest = buffers.first().map_or_else(
            || String::from("none"),
            |&(object, times)| {
                let title = object as crate::object::This;
                let size = crate::resource::buffer_bytes(title).map_or_else(
                    || "not a title buffer now".into(),
                    |(_, b)| format!("{b:#x} bytes"),
                );
                format!(
                    "{:.1} name the most-named object {object:#x} ({size})",
                    per(times)
                )
            },
        );
        let others: u64 = buffers.iter().skip(1).map(|entry| entry.1).sum();
        tracing::debug!(
            "  title barrier calls per frame: {}",
            line(&[
                ("calls", CALLS),
                ("passing nothing to the host", EMPTY_CALLS),
                ("ordering execute-indirect", CALLS_ORDERING_INDIRECT),
            ])
        );
        tracing::debug!(
            "  title barrier entries per frame: {}; of the buffer entries {busiest}, {:.1} name {} \
             other objects",
            line(&[
                ("buffer", BUFFER_ENTRIES),
                ("texture", TEXTURE_ENTRIES),
                ("buffer kept as globals", PASSED),
                (
                    "of those given any access (no global barrier takes the pair)",
                    ANY_ACCESS
                ),
                ("left out with SyncBefore NONE", DROPPED_BEFORE),
                ("left out with SyncAfter NONE", DROPPED_AFTER),
                ("texture passed on host textures", TEXTURES_PASSED),
                ("texture refused by the host (must be 0)", TEXTURES_REFUSED),
                ("full barriers for unknown groups", UNKNOWN_GROUPS),
                (
                    "full barriers for values outside the title's",
                    UNKNOWN_VALUES
                ),
            ]),
            per(others),
            buffers.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's barriers on title textures per frame: {}",
            line(&[
                ("ranges bracketed to a copy layout at submissions", BRACKETS),
                ("twins filled from their depth texture", TWINS_IN),
                ("depth textures filled from their twin", TWINS_OUT),
                ("twin copies not made (must be 0)", TWINS_NOT),
            ])
        );
        report_moves(per);
        let values = by_count(seen.values);
        let common: Vec<String> = values
            .iter()
            .take(10)
            .map(|(g, n)| format!("{} {:.1}", g.ops_text(), per(*n)))
            .collect();
        tracing::debug!(
            "  title barrier entries per frame by value, the ten most common of {}: {}",
            values.len(),
            common.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's record per frame: {}",
            line(&[
                (
                    "unclamped, bound as a UAV earlier and ordered since",
                    INDIRECT_BOUND_ORDERED
                ),
                (
                    "unclamped, bound as a UAV earlier and not ordered",
                    INDIRECT_BOUND_OPEN
                ),
                (
                    "unclamped, bound nowhere earlier in the list",
                    INDIRECT_ELSEWHERE
                ),
                ("clamped", INDIRECT_CLAMPED),
                ("first of their list", INDIRECT_FIRST),
            ])
        );
        tracing::debug!(
            "  commands per frame binding a UAV an earlier storing command of the list bound, \
             with no barrier call between (views a program picks by heap index unseen): {}",
            line(&[
                ("indirect executions", UNORDERED_INDIRECT),
                ("draws and dispatches", UNORDERED_OTHER),
            ])
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {}",
            line(&[
                ("title groups", SITE_TITLE),
                ("before card copies", SITE_COPY_BEFORE),
                ("between card copies", SITE_COPY_BETWEEN),
                ("after card copies", SITE_COPY_AFTER),
                ("before the dump's copies", SITE_DUMP),
                ("pipeline syncs", SITE_PIPELINE_SYNC),
                ("after a clamp", SITE_CLAMP_AFTER),
                ("between two draws into one target set", BETWEEN_DRAWS),
                ("syncs 0x420 seen", SYNC_420),
                ("syncs 0x418 seen", SYNC_418),
            ])
        );
    }

    /// How many places in the code, and layouts that do not hold a use, the
    /// report names at most.
    const PLACES_SHOWN: usize = 16;
    const LAYOUTS_SHOWN: usize = 8;

    /// The report's line of uses of title textures by the title's commands.
    fn report_moves(per: impl Fn(u64) -> f64) {
        let moved = hold(&MOVED).take().unwrap_or_default();
        let elsewhere = by_count(hold(&ELSEWHERE).take().unwrap_or_default());
        let mut places: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
        places.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
        let total = places.iter().fold([0u64; 7], |mut all, (_, n)| {
            all.iter_mut().zip(n).for_each(|(a, n)| *a += n);
            all
        });
        let row = |n: &[u64; 7]| n.map(|n| format!("{:.1}", per(n))).join(" / ");
        let by_place: Vec<String> = places
            .iter()
            .take(PLACES_SHOWN)
            .map(|((file, line), n)| {
                let short = file.rsplit(['/', '\\']).next().unwrap_or(file);
                format!("{short}:{line} {}", row(n))
            })
            .collect();
        let elsewhere: Vec<String> = elsewhere
            .iter()
            .take(LAYOUTS_SHOWN)
            .map(|&((left_in, needs), n)| {
                let left_in = super::layout_name(left_in);
                format!("layout {left_in} for state {needs:#x} {:.1}", per(n))
            })
            .collect();
        tracing::debug!(
            "  uses of title textures by the title's commands per frame (once per list, texture \
             and kind of use), by what the title's barriers said: in the same list all of it left \
             in a layout that holds the use / one that does not / a range named; in the lists \
             before, the same three; or never named (untracked, common layout): {} in all; by \
             place: {}; in a layout that does not hold the use (must be none): {}",
            row(&total),
            by_place.join("; "),
            if elsewhere.is_empty() {
                String::from("none")
            } else {
                elsewhere.join(", ")
            },
        );
    }
}
