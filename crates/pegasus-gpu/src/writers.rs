//! Diagnostics: which call chains in the title write the GPU memory the
//! layer tracks, and which bind root views. The point is to find the engine
//! code that knows what it writes and how large its buffers are; hooks
//! there could replace working it out afterwards (guards, write watching,
//! snapshots and compares).
//!
//! A guard fault (`crate::watch`) is raised by the first write into a
//! guarded block of view memory after the block was copied; the chain is
//! unwound from the faulting context. Memory the kernel write-watches takes no fault, so
//! its writers stay unknown; with `PEGASUS_WRITERS=1` ([`watching_writers`]) those
//! blocks are also made read-only after each refresh, only so the fault
//! names the writer (`crate::watch::observe`). Chains are kept per
//! reservation (`crate::regions`) and each is logged at least once.
//!
//! A fault gives the exact byte written, so each chain's faults are also
//! counted by the creation that holds that byte (`crate::bufobj::seen`,
//! either heap), with the buffer object there and what the title's events
//! say of the byte at that moment: inside an open write lock, final, ended
//! by a write of ours, outside any lock, or in memory whose locks are not
//! followed. Since only a block's first write faults, the faults that land
//! in blocks other creations share are counted too: their later writers go
//! unseen until a refresh marks the block again. A chain whose nearest frame
//! in the title's image or the layer's module is the layer's own is marked,
//! as a write of the layer's that the write watch hears nothing of.
//!
//! The title binds a root view by calling the command list (`crate::list`);
//! the chain kept is the title's frames above our method. That is done with
//! `PEGASUS_WRITERS=1` only, as it walks the stack at each of some
//! thousands of binds a frame on the recording threads.
//!
//! Addresses are logged raw; the log's "image mapped base=..." lines turn
//! them into offsets in the title's image.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Diagnostics::Debug as debug;
use windows_sys::Win32::System::LibraryLoader as loader;

use crate::bufobj::{
    self,
    seen::{Desc, Kind},
};

/// Frames kept of each chain.
pub(crate) const CHAIN_DEPTH: usize = 6;

/// Frames of the stack [`caller_chain`] looks through.
const NEAREST_FRAMES: usize = 16;

/// A chain: return addresses, nearest first, 0 past the last.
type Chain = [u64; CHAIN_DEPTH];

/// How often something was seen, and the lowest and highest address.
#[derive(Default, Clone, Copy)]
struct Spread {
    hits: u64,
    lowest_at: u64,
    highest_at: u64,
}

impl Spread {
    fn add(&mut self, address: u64) {
        if self.hits == 0 {
            (self.lowest_at, self.highest_at) = (address, address);
        } else {
            self.lowest_at = self.lowest_at.min(address);
            self.highest_at = self.highest_at.max(address);
        }
        self.hits += 1;
    }
}

/// What the written byte lay in at a fault, by the title's events.
#[derive(Clone, Copy)]
enum Lock {
    #[allow(clippy::enum_variant_names)]
    OpenLock,
    FinalRange,
    OurWrite,
    Unlocked,
    Unfollowed,
}

const LOCKS: usize = Lock::Unfollowed as usize + 1;

impl Lock {
    const ALL: [Lock; LOCKS] = [
        Lock::OpenLock,
        Lock::FinalRange,
        Lock::OurWrite,
        Lock::Unlocked,
        Lock::Unfollowed,
    ];

    fn describe(self) -> &'static str {
        match self {
            Lock::OpenLock => "in an open write lock",
            Lock::FinalRange => "in a final range",
            Lock::OurWrite => "in bytes one of our writes ended",
            Lock::Unlocked => "outside every open lock",
            Lock::Unfollowed => "in memory whose locks are not followed",
        }
    }
}

/// Faults counted by [`Lock`].
type ByLock = [u64; LOCKS];

/// The block that [`crate::watch::observe`] marks read-only.
const BLOCK: usize = 64 << 10;

/// A buffer object of `crate::bufobj` at the written byte: `None` if it is
/// in the class, else why it left.
type ObjectState = Option<&'static str>;

/// One chain's faults into one creation, or into none.
#[derive(Clone, Copy, Default)]
struct IntoCreation {
    spread: Spread,
    by_lock: ByLock,
    /// Faults into a 64 KiB block another creation also meets.
    in_shared_blocks: u64,
    /// The buffer object there at the last fault, if one was.
    object: Option<ObjectState>,
}

/// One chain's faults into one reservation.
#[derive(Default)]
struct Faults {
    spread: Spread,
    by_lock: ByLock,
    in_shared_blocks: u64,
    /// By the innermost creation holding the written byte
    /// (`crate::bufobj::seen`), or `None` for bytes in no creation.
    into: HashMap<Option<Desc>, IntoCreation>,
}

/// By chain and the reservation written (its base; 0 for none).
type FaultKey = (Chain, usize);

static FAULTS: Mutex<Option<HashMap<FaultKey, Faults>>> = Mutex::new(None);
/// The chains a report has shown already.
static SHOWN: Mutex<Option<HashSet<FaultKey>>> = Mutex::new(None);

/// By chain and root slot (graphics, or compute with bit 7 set).
type BinderKey = (Chain, u8);

static BINDERS: Mutex<Option<HashMap<BinderKey, Spread>>> = Mutex::new(None);
/// Of those, the binds no hooked engine setter gave a size for
/// (`crate::rootsize`).
static SIZELESS: Mutex<Option<HashMap<BinderKey, Spread>>> = Mutex::new(None);

/// Takes `m`'s lock, taking over a poisoned one as it stands.
fn hold<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `PEGASUS_WRITERS=1`: also name the first write to each 64 KiB block of
/// write-watched title memory after a refresh, as writes to view memory
/// are named. The kernel's write watch still decides the copies; the
/// read-only blocks only reveal who writes. Each such write costs a fault
/// and each refresh one protection change per block opened since, so a run
/// with it on says nothing about frame time. Root view binders are named
/// only with it on ([`view`]).
pub(crate) fn watching_writers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        pegasus_core::env::var_os("PEGASUS_WRITERS").is_some_and(|value| value == "1")
    })
}

/// Unwinds up to [`CHAIN_DEPTH`] frames from `context`, a copy of the faulting
/// thread's.
fn unwind(mut context: debug::CONTEXT) -> Chain {
    let mut chain: Chain = [0; CHAIN_DEPTH];
    for frame in &mut chain {
        let instruction = context.Rip;
        if instruction == 0 {
            break;
        }
        *frame = instruction;
        let mut image_base = 0u64;
        // SAFETY: lookups by address, and an unwind of our own copy of the
        // context; the stack it reads belongs to the faulting thread, which
        // is alive and stopped in its fault.
        unsafe {
            let function =
                debug::RtlLookupFunctionEntry(instruction, &mut image_base, std::ptr::null_mut());
            if function.is_null() {
                // A leaf function: its caller's address is on top of the stack.
                context.Rip = *(context.Rsp as *const u64);
                context.Rsp += 8;
            } else {
                let mut handler_data = std::ptr::null_mut();
                let mut establisher = 0u64;
                debug::RtlVirtualUnwind(
                    debug::UNW_FLAG_NHANDLER,
                    image_base,
                    instruction,
                    function,
                    &mut context,
                    &mut handler_data,
                    &mut establisher,
                    std::ptr::null_mut(),
                );
            }
        }
    }
    chain
}

/// A guard fault at `byte_at`, with the faulting thread's `context`: counts it
/// for the chain unwound from there.
pub(crate) fn fault(context: *const debug::CONTEXT, byte_at: usize) {
    // SAFETY: the faulting thread's context as the system gives it; a copy
    // is taken and only the copy is used.
    let chain = unwind(unsafe { *context });
    // What the written byte lies in now: its creation, the buffer object
    // there, and whether a write lock is open over it. Each lock is taken
    // on its own, as the hooks take them (the guards' lock is not held:
    // `crate::watch`'s handler lets it go first).
    let creation = bufobj::seen::holding(byte_at);
    let buffer_object = bufobj::holding(byte_at);
    // A buffer object in the class keeps count of its own write locks; one
    // that left the class is just a mirrored buffer again, and only the
    // write-combined heap's hooks follow its locks (`crate::wcheap::locked`).
    let lock = match &buffer_object {
        Some(o) if o.still_in_class() => {
            if o.write_locked() {
                Lock::OpenLock
            } else {
                Lock::Unlocked
            }
        }
        _ if crate::regions::in_wc_heap(byte_at, 1) => {
            match crate::wcheap::states(&[(byte_at, byte_at + 1)]).first() {
                Some(&[_, open, _]) if open > 0 => Lock::OpenLock,
                Some(&[ended, _, _]) if ended > 0 => Lock::FinalRange,
                Some(&[_, _, ours]) if ours > 0 => Lock::OurWrite,
                _ => Lock::Unlocked,
            }
        }
        _ => Lock::Unfollowed,
    };
    let block_start = byte_at & !(BLOCK - 1);
    let block_shared = bufobj::seen::meeting(block_start, block_start + BLOCK, 0).1 > 1;
    let object_state = buffer_object.as_ref().map(|o| o.demotion_words());
    let key = (chain, crate::regions::base_of(byte_at));
    let mut all = hold(&FAULTS);
    let faults = all.get_or_insert_with(HashMap::new).entry(key).or_default();
    let byte = byte_at as u64;
    faults.spread.add(byte);
    faults.by_lock[lock as usize] += 1;
    faults.in_shared_blocks += u64::from(block_shared);
    let into = faults.into.entry(creation).or_default();
    into.spread.add(byte);
    into.by_lock[lock as usize] += 1;
    into.in_shared_blocks += u64::from(block_shared);
    into.object = object_state;
}

/// If the nearest frame of `chain` in either the title's image or the
/// layer's module is the layer's (frames in other modules, like the
/// runtime's copy routines, are passed over): that frame's offset in the
/// layer's module.
fn layers_frame(chain: &Chain) -> Option<u64> {
    let layer_base = layer_module() as u64;
    for &frame in chain.iter().take_while(|&&f| f != 0) {
        if module_of(frame as usize) as u64 == layer_base {
            return Some(frame - layer_base);
        }
        if bufobj::rings::in_title(frame) != Some(false) {
            break;
        }
    }
    None
}

/// Faults by lock state, as the lines give them.
fn lock_words(by_lock: &ByLock) -> String {
    let listed: Vec<String> = Lock::ALL
        .iter()
        .filter(|&&l| by_lock[l as usize] != 0)
        .map(|&l| format!("{} {}", l.describe(), by_lock[l as usize]))
        .collect();
    if listed.is_empty() {
        "none".into()
    } else {
        listed.join(", ")
    }
}

/// A buffer object's state at the last fault, as the lines give it.
fn object_words(at_fault: Option<ObjectState>) -> String {
    at_fault.map_or_else(String::new, |state| match state {
        None => " (in a buffer object of the class)".into(),
        Some(reason) => format!(" (in a buffer object that left the class: {reason})"),
    })
}

/// The title bound a root view at `bound_at` (root `root_slot`, compute if
/// `on_compute`): keeps the title's frames above ours. `without_size`: the hooks
/// in the engine's setters are in and none stored a size for this address,
/// so the chain leads to a setter not hooked yet. Only when [`watching_writers`],
/// since it walks the stack at every bind.
pub(crate) fn view(on_compute: bool, root_slot: u32, bound_at: u64, without_size: bool) {
    if watching_writers() {
        let key = (
            caller_chain(),
            root_slot as u8 | if on_compute { 0x80 } else { 0 },
        );
        note_binder(&BINDERS, key, bound_at);
        if without_size {
            note_binder(&SIZELESS, key, bound_at);
        }
    }
}

/// Adds a bind at `bound_at` to `binders` under `key`; the lock is let go
/// before returning.
fn note_binder(binders: &Mutex<Option<HashMap<BinderKey, Spread>>>, key: BinderKey, bound_at: u64) {
    let mut held = hold(binders);
    let by_key = held.get_or_insert_with(HashMap::new);
    by_key.entry(key).or_default().add(bound_at);
}

/// The title's frames above whichever method or detour of ours is
/// running: the calling thread's frames outside our module, nearest first.
pub(crate) fn caller_chain() -> [u64; CHAIN_DEPTH] {
    title_chain_within::<NEAREST_FRAMES>()
}

/// [`caller_chain`] from only the nearest `NEAREST` frames of the stack,
/// ours included: for asks made deep inside the layer.
pub(crate) fn title_chain_within<const NEAREST: usize>() -> [u64; CHAIN_DEPTH] {
    let mut captured = [std::ptr::null_mut(); NEAREST];
    // SAFETY: `captured` has room for the frames asked for; this function's
    // own frame is skipped.
    let taken = unsafe {
        debug::RtlCaptureStackBackTrace(
            1,
            NEAREST as u32,
            captured.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let layer = layer_module();
    let outside = captured[..taken as usize]
        .iter()
        .map(|&f| f as usize)
        .filter(|&f| module_of(f) != layer);
    let mut out_of_layer: Chain = [0; CHAIN_DEPTH];
    for (into, frame) in out_of_layer.iter_mut().zip(outside) {
        *into = frame as u64;
    }
    out_of_layer
}

/// A chain as the lines give it: its frames, nearest first, joined by " < ".
pub(crate) fn chain_text(frames: &[u64; CHAIN_DEPTH]) -> String {
    let mut text = String::new();
    let mut joint = "";
    for &frame in frames.iter().take_while(|&&f| f != 0) {
        text.push_str(&format!("{joint}{frame:#x}"));
        joint = " < ";
    }
    text
}

/// The module holding `inside` (its handle, 0 for none), without taking a
/// reference to it.
pub(crate) fn module_of(inside: usize) -> usize {
    let mut handle = std::ptr::null_mut();
    let flags = loader::GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
        | loader::GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    // SAFETY: a lookup by address; no reference is taken.
    unsafe { loader::GetModuleHandleExW(flags, inside as *const u16, &mut handle) };
    handle as usize
}

/// Our own executable's module handle.
fn layer_module() -> usize {
    static OURS: OnceLock<usize> = OnceLock::new();
    // SAFETY: the handle of the process's own executable.
    *OURS.get_or_init(|| unsafe { loader::GetModuleHandleW(std::ptr::null()) } as usize)
}

/// Fault and creation counts of one kind of creation in one reservation,
/// across chains.
#[derive(Default)]
struct ByWhatWritten {
    fault_count: u64,
    creations: HashSet<usize>,
    chains: HashSet<Chain>,
    by_layer: u64,
    by_lock: ByLock,
    in_shared_blocks: u64,
    /// Smallest and largest creation, and the bytes written.
    sizes: Option<(usize, usize)>,
    written: Option<(u64, u64)>,
    /// Faults into buffer objects that left the class, by why, and into
    /// ones in it.
    left: BTreeMap<&'static str, u64>,
    into_class_objects: u64,
}

/// Logs the chains seen since the last report, most faults first, and any
/// no report has shown yet; then the same faults by what they wrote; then,
/// with [`watching_writers`], the root view binders. Starts the counts over.
pub(crate) fn say_writers() {
    let taken = hold(&FAULTS).take().unwrap_or_default();
    let all_faults: u64 = taken.values().map(|f| f.spread.hits).sum();
    let mut chains: Vec<(FaultKey, Faults)> = taken.into_iter().collect();
    chains.sort_by_key(|(_, f)| std::cmp::Reverse(f.spread.hits));
    let by_layer: u64 = chains
        .iter()
        .filter(|((chain, _), _)| layers_frame(chain).is_some())
        .map(|(_, f)| f.spread.hits)
        .sum();
    tracing::debug!(
        "  writers: {all_faults} guard faults from {} chains ({by_layer} from chains whose writing frame is the \
         layer's); the most frequent follow, each with what the written bytes lay in at the fault and the \
         creations they lie in (each fault's own address; only a block's first write after a refresh marked it \
         faults)",
        chains.len()
    );
    // Held to the end of the report, as it always has been.
    let mut shown_guard = hold(&SHOWN);
    let shown = shown_guard.get_or_insert_with(HashSet::new);
    for (rank, (key, faults)) in chains.iter().enumerate() {
        let first_time = shown.insert(*key);
        if rank >= 25 && !first_time {
            continue;
        }
        log_chain(key, faults);
    }
    log_groups(&chains);
    if watching_writers() {
        let binders = hold(&BINDERS).take().unwrap_or_default();
        log_binders("root view binders", "binder", binders);
        // Only when the hooks are in: the binds they miss.
        if let Some(sizeless) = hold(&SIZELESS).take() {
            log_binders(
                "root view binders without an engine size",
                "sizeless binder",
                sizeless,
            );
        }
    }
}

/// One chain's line of the report.
fn log_chain((frames, reservation): &FaultKey, faults: &Faults) {
    let mut into: Vec<(&Option<Desc>, &IntoCreation)> = faults.into.iter().collect();
    into.sort_by_key(|(_, i)| std::cmp::Reverse(i.spread.hits));
    let more = match into.len() {
        0..=3 => String::new(),
        n => format!("; and {} more", n - 3),
    };
    into.truncate(3);
    let top_creations: Vec<String> = into
        .iter()
        .map(|(creation, i)| match creation {
            Some(desc) => format!(
                "{}x {}{}",
                i.spread.hits,
                desc.describe(),
                object_words(i.object)
            ),
            None => format!(
                "{}x in no creation seen, at {:#x}..={:#x}",
                i.spread.hits, i.spread.lowest_at, i.spread.highest_at
            ),
        })
        .collect();
    let creations = faults.into.keys().filter(|c| c.is_some()).count();
    let in_none = if faults.into.contains_key(&None) {
        " and in none"
    } else {
        ""
    };
    // Worked out inside the macro's arguments, so only when the line prints.
    let layers = || {
        layers_frame(frames).map_or(String::new(), |offset| {
            format!(" (the layer's own write, at pegasus.exe+{offset:#x})")
        })
    };
    tracing::debug!(
        "  writer {}x in {reservation:#x} at {:#x}..={:#x}: {}{}; at the fault: {}; {} in 64 KiB blocks \
         that other creations also meet; written in {creations} creations{in_none}: {}{more}",
        faults.spread.hits,
        faults.spread.lowest_at,
        faults.spread.highest_at,
        chain_text(frames),
        layers(),
        lock_words(&faults.by_lock),
        faults.in_shared_blocks,
        top_creations.join("; "),
    );
}

/// The report's lines by what was written: each kind of creation (alike
/// but for start and size), and bytes in no creation, per reservation.
fn log_groups(chains: &[(FaultKey, Faults)]) {
    let mut by_what: HashMap<(usize, Option<Kind>), ByWhatWritten> = HashMap::new();
    for ((chain, reservation), faults) in chains {
        let from_layer = layers_frame(chain).is_some();
        for (creation, i) in &faults.into {
            let kind = creation.map(|d| d.creation_kind());
            let group = by_what.entry((*reservation, kind)).or_default();
            group.fault_count += i.spread.hits;
            group.chains.insert(*chain);
            if from_layer {
                group.by_layer += i.spread.hits;
            }
            for (sum, n) in group.by_lock.iter_mut().zip(i.by_lock) {
                *sum += n;
            }
            if let Some(desc) = creation {
                group.creations.insert(desc.base);
                group.sizes = Some(match group.sizes {
                    Some((low, high)) => (low.min(desc.bytes), high.max(desc.bytes)),
                    None => (desc.bytes, desc.bytes),
                });
            }
            group.written = Some(match group.written {
                Some((low, high)) => (low.min(i.spread.lowest_at), high.max(i.spread.highest_at)),
                None => (i.spread.lowest_at, i.spread.highest_at),
            });
            group.in_shared_blocks += i.in_shared_blocks;
            match i.object {
                Some(Some(why)) => *group.left.entry(why).or_insert(0) += i.spread.hits,
                Some(None) => group.into_class_objects += i.spread.hits,
                None => {}
            }
        }
    }
    let mut ranked: Vec<_> = by_what.into_iter().collect();
    // Most faults first; a stable sort, as before.
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1.fault_count));
    tracing::debug!(
        "  writers by what they wrote: {} kinds of creation (alike but for start and size) and memory in none, \
         per reservation; each with its faults, creations, writer chains and what the bytes lay in at the fault",
        ranked.len()
    );
    for ((reservation, kind), group) in &ranked {
        let objects = if group.into_class_objects == 0 && group.left.values().all(|&n| n == 0) {
            String::new()
        } else {
            let mut text = format!(
                "; buffer objects: {} faults in one in the class",
                group.into_class_objects
            );
            for (why, n) in &group.left {
                text.push_str(&format!(", {n} in one that left it by {why}"));
            }
            text
        };
        let written_in = match kind {
            Some(of_kind) => {
                let (low, high) = group.sizes.unwrap_or((usize::MAX, 0));
                let sizes = if low == high {
                    format!("{low} B")
                } else {
                    format!("{low} to {high} B")
                };
                format!(
                    "{} creations of {sizes}, {}",
                    group.creations.len(),
                    Desc::kind_words(of_kind)
                )
            }
            None => String::from("in no creation seen"),
        };
        let (low, high) = group.written.unwrap_or((u64::MAX, 0));
        tracing::debug!(
            "  written in {reservation:#x}: {}x at {low:#x}..={high:#x}, by {} chains ({} faults from the layer's \
             writes); at the fault: {}; {} in 64 KiB blocks that other creations also meet{objects}; {written_in}",
            group.fault_count,
            group.chains.len(),
            group.by_layer,
            lock_words(&group.by_lock),
            group.in_shared_blocks,
        );
    }
}

/// The report's lines of root view binders: a heading `what`, then up to
/// 25 chains, most binds first, each line starting with `each`.
fn log_binders(what: &str, each: &str, binders: HashMap<BinderKey, Spread>) {
    let binds: u64 = binders.values().map(|r| r.hits).sum();
    let mut binders: Vec<(BinderKey, Spread)> = binders.into_iter().collect();
    binders.sort_by_key(|(_, r)| std::cmp::Reverse(r.hits));
    tracing::debug!(
        "  {what}: {binds} binds from {} chains; the most frequent follow",
        binders.len()
    );
    for ((frames, root), range) in binders.iter().take(25) {
        let pipeline = if root & 0x80 == 0 {
            "graphics"
        } else {
            "compute"
        };
        tracing::debug!(
            "  {each} {}x {pipeline} slot {} at {:#x}..={:#x}: {}",
            range.hits,
            root & 0x7f,
            range.lowest_at,
            range.highest_at,
            chain_text(frames)
        );
    }
}

#[cfg(test)]
mod pinned {
    //! Pinned against the code before the rewrite.
    use super::*;

    #[test]
    fn chains_as_text() {
        assert_eq!(CHAIN_DEPTH, 6);
        assert_eq!(chain_text(&[0; CHAIN_DEPTH]), "");
        assert_eq!(chain_text(&[0x1400_0123, 0, 0, 0, 0, 0]), "0x14000123");
        assert_eq!(
            chain_text(&[0x10, 0x2f, 0xabc, 0, 0x99, 0]),
            "0x10 < 0x2f < 0xabc"
        );
        assert_eq!(
            chain_text(&[1, 2, 3, 4, 5, 6]),
            "0x1 < 0x2 < 0x3 < 0x4 < 0x5 < 0x6"
        );
    }

    #[test]
    fn modules_by_address() {
        let here = module_of(chains_as_text as fn() as usize);
        assert_ne!(here, 0);
        assert_eq!(module_of(modules_by_address as fn() as usize), here);
        assert_eq!(module_of(0), 0);
        // This test binary's own frames are left out of a title chain.
        let walked = caller_chain();
        assert!(
            walked
                .iter()
                .all(|&f| f == 0 || module_of(f as usize) != here)
        );
        let within = title_chain_within::<4>();
        assert!(
            within
                .iter()
                .all(|&f| f == 0 || module_of(f as usize) != here)
        );
    }
}
