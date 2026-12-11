//! Counted counters for the diagnostics report.
//!
//! Every counter is a relaxed atomic in a fixed bank, indexed by a small enum, so counting costs
//! one `fetch_add` on the build path and nothing else. Release builds keep counting (it is
//! cheaper than a branch on a feature) but only diagnostics builds read and reset the banks.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pegasus_shader::emit::sites;

/// A fixed set of counters that the report drains.
pub(super) struct Bank<const N: usize>([AtomicU64; N]);

impl<const N: usize> Bank<N> {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; N])
    }

    pub(super) fn add(&self, slot: usize, n: u64) {
        self.0[slot].fetch_add(n, Relaxed);
    }

    /// Every counter's value, each reset to zero.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn drain(&self) -> [u64; N] {
        std::array::from_fn(|slot| self.0[slot].swap(0, Relaxed))
    }

    /// Every counter's value, left as it is.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn peek(&self) -> [u64; N] {
        std::array::from_fn(|slot| self.0[slot].load(Relaxed))
    }
}

/// Things the hooks do or refuse, counted since the last report.
#[derive(Clone, Copy, Debug)]
pub(super) enum Counted {
    /// Bottom levels built in full, updated, rehydrated; structure copies; top levels built.
    Built,
    Updated,
    Rehydrated,
    StructureCopied,
    TopBuilt,
    /// An update asked of a structure that does not take one: built in full instead.
    UpdateWithoutSource,
    /// A copy whose source has no host structure.
    CopyWithoutSource,
    /// The title gave back memory where a structure stood, or where none did.
    FreedStructure,
    FreedOther,
    /// A buffer, scratch or upload memory could not be had.
    OutOfMemory,
    /// The title's list has no host list being recorded.
    NoList,
    /// A rehydrate built into the range of the structure it replaces.
    RehydrateInPlace,
    /// Packed index buffers decoded; quantised geometries decoded, and their vertices.
    IndicesDecoded,
    PositionsDecoded,
    PositionVertices,
    /// The title's own calls.
    BuildCalls,
    RehydrateCalls,
    CopyCalls,
    /// Compacting copies made as compactions, and their bytes before and after.
    Compacted,
    CompactedFromBytes,
    CompactedToBytes,
    /// Compacting copies made as clones: no `ALLOW_COMPACTION`, size not written yet.
    CompactUnflagged,
    CompactUnread,
    /// Copies of a mode other than clone and compact (made as clones).
    CopyOtherMode,
    /// Compacted-size asks: seen, answered, of a structure without `ALLOW_COMPACTION`, to a
    /// destination the title does not read back, of another info type, with no post-build buffer.
    SizeAsked,
    SizeGiven,
    SizeUnflagged,
    SizeNoCopy,
    SizeOtherType,
    SizeNoBuffer,
    /// Geometry transforms placed in upload memory.
    Transforms,
    /// Prebuilds answered with the host's sizes, by the console library, with a stream description.
    PrebuildBottom,
    PrebuildTop,
    PrebuildConsole,
    PrebuildStream,
    /// Structures that ended with the streamed memory holding them, and of those, ones in no slab.
    EndedWithMemory,
    EndedOutsideSlab,
    /// Rehydrates at an address where a structure already stands.
    RehydrateOver,
    /// Instances naming a structure that ended with its memory.
    #[cfg(feature = "diagnostics")]
    NamedEnded,
    SlabsMade,
    SlabsReleased,
    /// Blocks of the title's structure memory: made, released, left to the title's own function.
    BlocksMade,
    BlocksReleased,
    BlocksByTitle,
    /// Builds and copies refused: host size over the title's range, address in no range.
    TooLarge,
    Unplaced,
    /// Frees of an address that is neither an arena range nor a block.
    FreedNeither,
    /// Buffers discarded because they met streamed memory's address range.
    SetAside,
    /// Builds refused for their scratch: none named, not card memory, too short, misaligned.
    ScratchNone,
    ScratchNotOwned,
    ScratchShort,
    ScratchUnaligned,
    /// Updates whose last update wrote a compacted size other than the full build's.
    UpdateResized,
}

const EVENTS: usize = Counted::UpdateResized as usize + 1;
static EVENT_BANK: Bank<EVENTS> = Bank::new();

impl Counted {
    pub(super) fn note(self) {
        EVENT_BANK.add(self as usize, 1);
    }

    pub(super) fn note_n(self, n: u64) {
        EVENT_BANK.add(self as usize, n);
    }
}

/// The events since the last report, read by [`Counted`].
#[cfg(feature = "diagnostics")]
pub(super) struct CountedSince([u64; EVENTS]);

#[cfg(feature = "diagnostics")]
impl CountedSince {
    pub(super) fn drain() -> CountedSince {
        CountedSince(EVENT_BANK.drain())
    }

    pub(super) fn of(&self, event: Counted) -> u64 {
        self.0[event as usize]
    }
}

/// Why a geometry or a set of instances gets no host structure. The first group is read from
/// the description alone, so the prebuild answers 0 for those; the rest only a build sees.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Rejection {
    BadVertexFormat,
    BadIndexFormat,
    /// A stride that is not a multiple of the vertex component, or a host address not on the
    /// element size.
    Misaligned,
    /// A vertex, index or instance buffer the layer keeps no card copy of.
    NoHostCopy,
    NotTriangles,
    /// Descriptions given through an array of pointers.
    PointerArray,
    /// A description that could not be read.
    NotReadable,
    /// Vertex format 16 whose 32-byte header in front of the vertices is not readable.
    NoQuantisedHeader,
}

static REFUSED_BUILDS: Bank<8> = Bank::new();
static ZERO_PREBUILDS: Bank<8> = Bank::new();

impl Rejection {
    /// Every refusal, in [`Rejection::index`] order.
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    pub(super) const ALL: [Rejection; 8] = [
        Rejection::BadVertexFormat,
        Rejection::BadIndexFormat,
        Rejection::Misaligned,
        Rejection::NoHostCopy,
        Rejection::NotTriangles,
        Rejection::PointerArray,
        Rejection::NotReadable,
        Rejection::NoQuantisedHeader,
    ];

    pub(super) fn index(self) -> usize {
        usize::from(self as u8)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn name(self) -> &'static str {
        const NAMES: [&str; 8] = [
            "vertex format",
            "index format",
            "alignment",
            "no card copy",
            "procedural",
            "array of pointers",
            "unreadable",
            "format 16 header",
        ];
        NAMES[self.index()]
    }

    /// Counts a build that this refused.
    pub(super) fn refused(self) {
        REFUSED_BUILDS.add(self.index(), 1);
    }

    /// Counts a prebuild answered with zero sizes because of this.
    pub(super) fn answered_zero(self) {
        ZERO_PREBUILDS.add(self.index(), 1);
    }

    /// The refused builds and the zero prebuilds since the last report, by [`Rejection::index`].
    #[cfg(feature = "diagnostics")]
    pub(super) fn drain() -> ([u64; 8], [u64; 8]) {
        (REFUSED_BUILDS.drain(), ZERO_PREBUILDS.drain())
    }
}

/// What happened to the copies of positions and the instance arrays.
#[derive(Clone, Copy)]
pub(super) enum Positions {
    CopiesWritten,
    /// Of those, written into the range the structure already had.
    CopiesInPlace,
    CopiedTriangles,
    /// No room in the pool for a copy.
    CopiesRefused,
    /// Copies of a structure copy.
    CopiesCopied,
    ArraysWritten,
    ArraysRefused,
    /// Instances whose bottom level has a copy, and whose bottom level has none.
    #[cfg(feature = "diagnostics")]
    InstancesWithCopy,
    #[cfg(feature = "diagnostics")]
    InstancesWithoutCopy,
    /// Arrays made again elsewhere for a top level that had one (expected to stay 0).
    ArraysMoved,
}

const POSITION_EVENTS: usize = Positions::ArraysMoved as usize + 1;
static POSITION_BANK: Bank<POSITION_EVENTS> = Bank::new();

impl Positions {
    pub(super) fn note(self) {
        POSITION_BANK.add(self as usize, 1);
    }

    pub(super) fn note_n(self, n: u64) {
        POSITION_BANK.add(self as usize, n);
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn drain() -> [u64; POSITION_EVENTS] {
        POSITION_BANK.drain()
    }
}

/// View-heap slots that show structures (`super::slots`); counted since the start.
#[derive(Clone, Copy)]
pub(super) enum SlotEvent {
    /// A slot remake handed to the retire queue at a build's submission, and one that ran.
    RemakeQueued,
    RemakeRan,
    /// A slot written before the host side was ready.
    MadeUnready,
    /// Dispatches of programs that read structures from the heap, and of those, ones while no
    /// slot showed a structure.
    Dispatches,
    NoneShown,
}

static SLOT_BANK: Bank<5> = Bank::new();

impl SlotEvent {
    pub(super) fn note(self) {
        SLOT_BANK.add(self as usize, 1);
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn totals() -> [u64; 5] {
        SLOT_BANK.peek()
    }
}

/// What became of a translated program's structure binding.
#[derive(Clone, Copy)]
pub(super) enum Bound {
    /// Bound to a host top level, or to the empty one.
    Host,
    Empty,
    /// Dispatch dropped before the host side was ready.
    DroppedUnready,
    /// Bound with its walks of title memory in place of queries.
    Walks,
}

static PROGRAM_BANKS: [Bank<4>; sites::PROGRAMS] = [const { Bank::new() }; sites::PROGRAMS];

/// Programs outside the site table whose replacement declares structure views, by hash.
#[cfg(feature = "diagnostics")]
static DECLARED_VIEWS: Mutex<Vec<(String, [u64; 3])>> = Mutex::new(Vec::new());

impl Bound {
    /// Counts this for the program `hash` (hex, as logs name it).
    pub(super) fn note(self, hash: &str) {
        let listed = u64::from_str_radix(hash, 16).ok().and_then(sites::program);
        if let Some(program) = listed {
            PROGRAM_BANKS[program].add(self as usize, 1);
            return;
        }
        #[cfg(feature = "diagnostics")]
        if !matches!(self, Bound::Walks) {
            let mut declared = DECLARED_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            let at = match declared.iter().position(|(h, _)| h == hash) {
                Some(at) => at,
                None => {
                    declared.push((hash.to_owned(), [0; 3]));
                    declared.len() - 1
                }
            };
            declared[at].1[self as usize] += 1;
        }
    }

    /// Per listed program its [`Bound`] counts, and the declared programs', since the last report.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::type_complexity)]
    pub(super) fn drain() -> (Vec<[u64; 4]>, Vec<(String, [u64; 3])>) {
        let listed = PROGRAM_BANKS.iter().map(Bank::drain).collect();
        let mut kept = DECLARED_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        (listed, std::mem::take(&mut *kept))
    }
}

/// The device's ray tracing tier as D3D12 numbers it (`11` for 1.1).
pub(super) static TIER: AtomicU64 = AtomicU64::new(0);
/// The most bytes of the layer's own scratch one rehydrate call used.
pub(super) static SCRATCH_PEAK: AtomicU64 = AtomicU64::new(0);
/// Tables of live bottom levels made for top-level builds, since the last report.
pub(super) static TABLES_MADE: AtomicU64 = AtomicU64::new(0);
/// Structure buffers made before streamed memory's range was reserved that overlap it (a
/// total since the start).
pub(super) static MET_AT_OPEN: AtomicU64 = AtomicU64::new(0);

/// [`first_sight`] for a name, copied only the first time (these run on every dispatch bind).
fn first_named(seen: &Mutex<Vec<String>>, name: &str) -> bool {
    let mut said = seen.lock().unwrap_or_else(|e| e.into_inner());
    let new = !said.iter().any(|known| known == name);
    if new {
        said.push(name.to_owned())
    }
    new
}

/// The first time `key` is seen in `seen`; for log lines said once per distinct value.
pub(super) fn first_sight<T: PartialEq>(seen: &Mutex<Vec<T>>, key: T) -> bool {
    let mut said = seen.lock().unwrap_or_else(|e| e.into_inner());
    let new = !said.contains(&key);
    if new {
        said.push(key)
    }
    new
}

/// A listed program bound with its walks of title memory instead of its queries (its
/// translation says why); each program is logged once.
pub(crate) fn walks_bound(program: &str) {
    Bound::Walks.note(program);
    static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    if first_named(&LOGGED, program) {
        tracing::warn!(
            hash = program,
            "host ray tracing: a program with query sites runs with its walks (its translation says why)"
        );
    }
}

/// Programs bound since the last report that walk the console's structures in title memory,
/// which nothing builds, with their dispatches.
#[cfg(feature = "diagnostics")]
static UNBUILT_WALKS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// A program that reads title memory by address and traces no host structure was bound for a
/// dispatch: one of the title's programs with a node test that is neither in the site table nor
/// replaced. Each program is logged once; diagnostics builds count its dispatches.
pub(crate) fn walks_unbuilt(program: &str) {
    static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    if first_named(&LOGGED, program) {
        tracing::warn!(
            hash = program,
            "host ray tracing: a program walks the console's structures, which nothing builds"
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut walks = UNBUILT_WALKS.lock().unwrap_or_else(|e| e.into_inner());
        match walks.iter_mut().find(|(hash, _)| hash == program) {
            Some((_, n)) => *n += 1,
            None => walks.push((program.to_owned(), 1)),
        }
    }
}

/// [`walks_unbuilt`]'s programs and dispatches since the last report.
#[cfg(feature = "diagnostics")]
pub(super) fn take_unbuilt() -> Vec<(String, u64)> {
    std::mem::take(&mut *UNBUILT_WALKS.lock().unwrap_or_else(|e| e.into_inner()))
}
