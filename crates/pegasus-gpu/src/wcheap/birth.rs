//! The creation under way on each thread: what `gbuf_create_resource` was
//! asked for, which ring-making functions it runs inside, and what became
//! of the resource the layer registered during it.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use crate::bufobj::{BufferObject, LeftOut, ObjectHeap};
use crate::shadow::RegisteredAs as Became;

use super::{TitleResource, UAV_BIND, cpu_kind, gpu_write_bind, readback_mark, texture_format};

/// The copy-destination bit that the object-ring rule ignores.
const COPY_DEST_BIT: u16 = 0x100;

/// Title functions whose calls nest around a creation.
#[derive(Clone, Copy)]
enum Around {
    /// `gbuf_ring_fill`: whatever is created inside is a ring member.
    RingFill,
    /// A maker of rings whose GPU-written members the GPU owns.
    GpuRings,
    /// A maker of rings whose members are `crate::bufobj` objects.
    ObjectRings,
}

/// How a creation sits among the ring functions.
#[derive(Clone, Copy)]
enum Membership {
    /// Not inside `gbuf_ring_fill`.
    Loose,
    /// A ring member; whether a GPU-rings maker and an object-rings maker
    /// were open around it.
    Member { gpu: bool, objects: bool },
}

impl Membership {
    #[cfg(feature = "diagnostics")]
    fn is_member(self) -> bool {
        matches!(self, Membership::Member { .. })
    }

    /// A member of an ordinary ring, whose GPU-written members stay in
    /// the title's own copy.
    fn left_to_title(self) -> bool {
        matches!(self, Membership::Member { gpu: false, .. })
    }

    fn of_object_ring(self) -> bool {
        matches!(self, Membership::Member { objects: true, .. })
    }
}

/// The arguments of the creation, as `creating` got them.
#[derive(Clone, Copy)]
struct CreateArgs {
    binds: u16,
    flags: u16,
    /// The init carried no memory, so the creation allocates it (from this
    /// heap when cpu_kind is 0 or 1).
    allocating: bool,
    filled: bool,
    membership: Membership,
}

impl CreateArgs {
    fn is_texture(&self) -> bool {
        texture_format(self.flags)
    }

    /// The bind `crate::bufobj::decide` is asked with. A member of an
    /// object ring is judged without its copy-destination bit, which none
    /// of the title's GPU writes to such members use.
    fn rule_bind(&self) -> u16 {
        let drop_copy_dest = self.membership.of_object_ring() && self.binds & UAV_BIND == 0;
        match drop_copy_dest {
            true => self.binds & !COPY_DEST_BIT,
            false => self.binds,
        }
    }

    /// The take's own rule, before any range check: allocated here with a
    /// bind the GPU writes through.
    fn gpu_kind(&self) -> bool {
        self.allocating && gpu_write_bind(self.rule_bind()) && cpu_kind(self.flags) < 2
    }

    /// A readback object (`crate::copyback::readbacks`): unordered access,
    /// the readback mark, memory the creation allocated in either heap.
    /// Takes the range and says whether it is in the coherent heap; `None`
    /// when it is not one, or the range could not be taken.
    fn take_readback(&self, at: usize, bytes: usize) -> Option<bool> {
        let asked = self.allocating && self.binds & UAV_BIND != 0 && readback_mark(self.flags);
        if !asked || self.is_texture() || bytes == 0 {
            return None;
        }
        let in_coherent_heap = crate::regions::in_coherent(at, bytes);
        let in_a_heap = in_coherent_heap || crate::regions::in_wc_heap(at, bytes);
        (in_a_heap && crate::regions::take(at, bytes)).then_some(in_coherent_heap)
    }

    /// Whether `[at, at + bytes)` becomes the GPU's: `None` when the
    /// buffer is no candidate, else the take or the reason it stays with
    /// title memory. The take itself is tried last.
    fn take_buffer(&self, at: usize, bytes: usize) -> Option<Result<(), Left>> {
        let candidate =
            self.gpu_kind() && !self.is_texture() && crate::regions::in_wc_heap(at, bytes);
        if !candidate {
            return None;
        }
        Some(if self.membership.left_to_title() {
            Err(Left::PlainRing)
        } else if readback_mark(self.flags) {
            Err(Left::ReadbackRing)
        } else if crate::regions::take(at, bytes) {
            Ok(())
        } else {
            Err(Left::AlreadyGpu)
        })
    }
}

/// What the layer's registration inside the creation came to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Claim {
    /// Nothing was registered yet.
    Open,
    /// Registered and left with title memory, or a buffer object.
    Settled,
    /// Taken as the GPU's.
    Gpu { at: usize, bytes: usize },
    /// Taken as a readback object.
    Readback { at: usize },
}

impl Claim {
    fn taken_at(self) -> Option<usize> {
        match self {
            Claim::Gpu { at, .. } | Claim::Readback { at } => Some(at),
            Claim::Open | Claim::Settled => None,
        }
    }
}

/// Why a candidate for the take stays with title memory (counted in
/// diagnostics builds).
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Left {
    /// A member of a ring whose members are not taken.
    PlainRing,
    /// Bit 2 of the GPU kind: the title reads it back.
    ReadbackRing,
    /// Part of the range is the GPU's already.
    AlreadyGpu,
}

#[cfg(feature = "diagnostics")]
pub(super) const LEFT_KINDS: usize = 3;

/// The facts of a creation under way: plain values, copied in and out.
#[derive(Clone, Copy)]
struct Birth {
    request: CreateArgs,
    claim: Claim,
    /// `crate::bufobj`'s verdict once the memory is known.
    rule: Option<Result<ObjectHeap, LeftOut>>,
}

// The depths and the facts live in cells of plain values, which need no
// destructor: they can be read and written at any time, even while the
// thread is being torn down, and every call that finds no creation under
// way returns quietly then. Only the object (an `Arc`) has a cell that is
// destroyed with the thread, and only a creation that made one, or the
// start and end of a creation, touch it.
thread_local! {
    /// Open calls of each `Around` function on this thread.
    static DEPTH: [Cell<u32>; 3] = const { [const { Cell::new(0) }; 3] };
    static BIRTH: Cell<Option<Birth>> = const { Cell::new(None) };
    /// The object the registration made, until the creation returns.
    static OBJECT: RefCell<Option<Arc<BufferObject>>> = const { RefCell::new(None) };
}

fn nest(around: Around, starting: bool) {
    DEPTH.with(|depths| {
        let depth = &depths[around as usize];
        depth.set(match starting {
            true => depth.get() + 1,
            false => depth.get().saturating_sub(1),
        });
    });
}

/// The facts of the creation under way, without its object.
fn current() -> Option<(CreateArgs, Claim, Option<Result<ObjectHeap, LeftOut>>)> {
    BIRTH.with(Cell::get).map(|b| (b.request, b.claim, b.rule))
}

/// Stores the facts back after a step of the creation changed them. Each
/// step reads the cell once and writes it once.
fn store(birth: Birth) {
    BIRTH.with(|cell| cell.set(Some(birth)));
}

/// `gbuf_ring_fill` starts (`starting`) or finishes on this thread;
/// buffers created in between are ring members.
pub fn ring_filling(starting: bool) {
    nest(Around::RingFill, starting);
}

/// One of the functions whose rings the GPU owns (the shallow-water rings,
/// the ray-tracing instance rings, the rings of `gbuf_ring_create_rw_uav3_q`)
/// starts or finishes on this thread: ring members with a GPU-write bind
/// created in between are taken.
pub fn taken_rings_making(starting: bool) {
    nest(Around::GpuRings, starting);
}

/// A function whose ring members are `crate::bufobj` objects in spite of
/// their copy-destination bind (the rec64 ring) starts or finishes on this
/// thread: members created in between join that class when its other rules
/// hold. No title code points a copy or an unordered view at such a
/// member; if one ever wrote it, the object would leave the class the
/// usual way (`crate::bufobj::Demotion`).
pub fn object_rings_making(starting: bool) {
    nest(Around::ObjectRings, starting);
}

/// Returns `(is_ring, is_taken_ring, is_object_ring)` for the calling thread's
/// active ring creation nesting depth (`gbuf_ring_fill` / `taken_rings_making` /
/// `object_rings_making`).
#[inline]
#[must_use]
pub fn current_ring_context() -> (bool, bool, bool) {
    DEPTH.with(|depths| {
        let is_ring = depths[Around::RingFill as usize].get() > 0;
        let is_taken_ring = is_ring && depths[Around::GpuRings as usize].get() > 0;
        let is_object_ring = is_ring && depths[Around::ObjectRings as usize].get() > 0;
        (is_ring, is_taken_ring, is_object_ring)
    })
}

/// Bind flags, mem_flags, ring member.
#[cfg(feature = "diagnostics")]
type UnderWay = (u16, u16, bool);

/// Diagnostics: the creation under way here as [`creating`] saw it.
#[cfg(feature = "diagnostics")]
pub(crate) fn creation_under_way() -> Option<UnderWay> {
    let (request, ..) = current()?;
    Some((request.binds, request.flags, request.membership.is_member()))
}

/// `gbuf_create_resource` is about to run with bind flags `binds` and
/// mem_flags `flags`. `allocating`: its init names no memory, so it
/// allocates some; `filled`: it will copy initial data in.
pub fn creating(binds: u16, flags: u16, allocating: bool, filled: bool) {
    let [fill, gpu, objects] = DEPTH.with(|depths| depths.each_ref().map(Cell::get));
    let membership = match fill {
        0 => Membership::Loose,
        _ => Membership::Member {
            gpu: gpu > 0,
            objects: objects > 0,
        },
    };
    let request = CreateArgs {
        binds,
        flags,
        allocating,
        filled,
        membership,
    };
    BIRTH.with(|cell| {
        cell.set(Some(Birth {
            request,
            claim: Claim::Open,
            rule: None,
        }))
    });
    // An object left over from a creation that never reported its end.
    OBJECT.with_borrow_mut(Option::take);
}

/// `crate::shadow::register` is registering a buffer resource over
/// `[at, at + bytes)`. The first registration inside a creation is the
/// created buffer: taken as the GPU's when the take's rule holds (with
/// whether title memory has initial data), else a `crate::bufobj` object
/// when that class's rule holds, else mirrored.
pub(crate) fn registering(at: usize, bytes: usize) -> Became {
    let Some(mut birth) = BIRTH.with(Cell::get) else {
        return Became::TitleCopied;
    };
    if birth.claim != Claim::Open {
        return Became::TitleCopied;
    }
    let request = birth.request;
    // Readback objects first: the GPU's from now on in either heap; title
    // memory gets what the lists declare written, copied back behind their
    // submissions, and the title bytes go up once when the copy is made.
    if let Some(coherent_heap) = request.take_readback(at, bytes) {
        birth.claim = Claim::Readback { at };
        birth.rule = Some(Err(LeftOut::ReadbackObject));
        store(birth);
        crate::copyback::readbacks::created(at, bytes, coherent_heap);
        return Became::GpuOwned(true);
    }
    let take = request.take_buffer(at, bytes);
    let won = matches!(take, Some(Ok(())));
    // A buffer the GPU took is out of the object class for its bind;
    // otherwise the class decides (the API's creation is its registration).
    let (rule, made) = if won {
        (Some(Err(LeftOut::GpuWrite)), None)
    } else if request.allocating && bytes > 0 && !request.is_texture() {
        let verdict = crate::bufobj::decide(request.rule_bind(), request.flags, at, bytes);
        let made = verdict.ok().map(|heap| {
            BufferObject::track(at, bytes, request.binds, request.flags, heap, true, false)
        });
        (Some(verdict), made)
    } else {
        (None, None)
    };
    birth.claim = if won {
        Claim::Gpu { at, bytes }
    } else {
        Claim::Settled
    };
    if rule.is_some() {
        birth.rule = rule;
    }
    store(birth);
    #[cfg(feature = "diagnostics")]
    if let Some(Err(left)) = take {
        super::tally::TALLY.left[left as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    match (made, won) {
        (Some(object), _) => {
            OBJECT.with_borrow_mut(|held| *held = Some(Arc::clone(&object)));
            Became::Uploaded(object)
        }
        (None, true) => Became::GpuOwned(request.filled),
        (None, false) => Became::TitleCopied,
    }
}

/// The start of the range this thread's creation took, if it took one.
pub(super) fn own_take() -> Option<usize> {
    current().and_then(|(_, claim, _)| claim.taken_at())
}

/// Whether the creation under way here is a ring member.
#[cfg(feature = "diagnostics")]
pub(super) fn ring_member() -> bool {
    current().is_some_and(|(request, ..)| request.membership.is_member())
}

/// `gbuf_create_resource` returned on this thread, `succeeded` or not. A
/// take made inside a failed creation is handed back.
pub fn create_ended(succeeded: bool) {
    // An object registered inside a creation that failed is removed by its
    // resource's release; nothing names it here.
    OBJECT.with_borrow_mut(Option::take);
    let Some(birth) = BIRTH.with(Cell::take) else {
        return;
    };
    if succeeded && let Some(Err(reason)) = birth.rule {
        crate::bufobj::left_out(reason);
    }
    match birth.claim {
        // Counted with the readback objects, not with the taken buffers.
        Claim::Readback { at } => {
            if !succeeded {
                crate::copyback::readbacks::released(at);
                give_back(at);
            }
        }
        Claim::Gpu { at, bytes } => {
            if succeeded {
                #[cfg(feature = "diagnostics")]
                count_take(&birth.request, bytes);
                #[cfg(not(feature = "diagnostics"))]
                {
                    let _unused = bytes;
                }
            } else {
                give_back(at);
                #[cfg(feature = "diagnostics")]
                super::tally::TALLY
                    .failed
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Claim::Open => {
            // The take's rule held, yet no resource was registered.
            #[cfg(feature = "diagnostics")]
            if succeeded && birth.request.gpu_kind() {
                let unregistered = &super::tally::TALLY.unregistered;
                unregistered.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Claim::Settled => {}
    }
}

/// The range at `at` is no longer the GPU's and its card copy goes.
fn give_back(at: usize) {
    crate::regions::untake(at);
    crate::shadow::let_go_taken(at as u64);
}

/// Diagnostics: a take that stood, by bind (unordered access or copy
/// destination) and initial data, and by ring membership.
#[cfg(feature = "diagnostics")]
fn count_take(request: &CreateArgs, bytes: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let tally = &super::tally::TALLY;
    let copy_dest = request.binds & UAV_BIND == 0;
    let class = 2 * usize::from(copy_dest) + usize::from(request.filled);
    tally.taken[class][0].fetch_add(1, Relaxed);
    tally.taken[class][1].fetch_add(bytes as u64, Relaxed);
    if request.membership.is_member() {
        super::tally::RING_TAKES[0].fetch_add(1, Relaxed);
        super::tally::RING_TAKES[1].fetch_add(bytes as u64, Relaxed);
    }
}

/// The creation that allocated `buffer`'s memory has returned. The
/// `crate::bufobj` object it made, if any, enters that registry at the
/// start its registration gave; with no API registration at all, one is
/// made now at count x stride if the class's rule holds. Objects still
/// registered over the memory whose release never came are let go.
/// True when there is an object and it sits at the buffer's memory.
pub(super) fn object_at_return(buffer: &TitleResource) -> bool {
    let Some(mut birth) = BIRTH.with(Cell::get) else {
        return false;
    };
    let (request, claim) = (birth.request, birth.claim);
    let held = OBJECT.with_borrow_mut(Option::take);
    let (base, size) = (buffer.address, buffer.bytes);
    let object = match held {
        Some(registered) => {
            if registered.base != base {
                off_memory_once(registered.base, base);
            }
            Some(registered)
        }
        None if claim == Claim::Open && base != 0 && size > 0 && !buffer.is_texture() => {
            let verdict = crate::bufobj::decide(request.rule_bind(), request.flags, base, size);
            birth.rule = Some(verdict);
            store(birth);
            verdict.ok().map(|heap| {
                let fresh = BufferObject::track(
                    base,
                    size,
                    request.binds,
                    request.flags,
                    heap,
                    false,
                    false,
                );
                crate::shadow::register_object(Arc::clone(&fresh));
                fresh
            })
        }
        None => None,
    };
    #[cfg(feature = "diagnostics")]
    seen_at_return(buffer, birth.rule, object.as_deref());
    let displaced = match &object {
        Some(entered) => crate::bufobj::created(entered),
        None => crate::bufobj::allocated_over(base, size),
    };
    for old in &displaced {
        crate::shadow::let_go_object(old);
    }
    object.is_some_and(|object| object.base == base)
}

fn off_memory_once(registered: usize, memory: usize) {
    const TEXT: &str = concat!(
        "buffer objects: the resource registered inside a creation ",
        "is not at the buffer's memory (said once)",
    );
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            registered = format_args!("{registered:#x}"),
            memory = format_args!("{memory:#x}"),
            "{TEXT}"
        );
    });
}

/// Diagnostics: the creation and what became of it, for buffers that start
/// in either heap.
#[cfg(feature = "diagnostics")]
fn seen_at_return(
    buffer: &TitleResource,
    rule: Option<Result<ObjectHeap, LeftOut>>,
    object: Option<&BufferObject>,
) {
    use crate::bufobj::seen::CreationVerdict as Shown;
    let base = buffer.address;
    if !crate::regions::in_wc_heap(base, 0) && !crate::regions::in_coherent(base, 0) {
        return;
    }
    let shown = match rule {
        Some(Ok(heap)) => Shown::InClass(heap),
        Some(Err(out)) => Shown::Excluded(out),
        None if buffer.is_texture() => Shown::TextureObject,
        None => Shown::NotDecided,
    };
    crate::bufobj::seen::seen(base, buffer.bytes, false, shown, object);
}

/// `gbuf_create_resource` succeeded for `buffer` with memory the caller
/// supplied (the init's memory field), so nothing was allocated. If that
/// memory starts in one of the two heaps it is judged by
/// `crate::bufobj::decide` like an allocated buffer, plus two rules: no API
/// resource was registered inside the creation (that one stays mirrored),
/// and no registered buffer or object holds any of its bytes (an alias over
/// a live owner whose events already say when the bytes change; nothing is
/// let go). If it passes it is registered now at count x stride, and
/// `gbuf_release` reports its end ([`super::buffer_releasing`]).
pub fn created_borrowed(buffer: TitleResource) {
    let base = buffer.address;
    let size = buffer.bytes;
    let watched = super::BORROWED_WATCHED.load(std::sync::atomic::Ordering::Relaxed);
    if !watched || base == 0 || size == 0 || buffer.is_texture() {
        return;
    }
    let in_a_heap = crate::regions::in_wc_heap(base, 0) || crate::regions::in_coherent(base, 0);
    if !in_a_heap {
        return;
    }
    let Some((request, claim, _)) = current() else {
        return;
    };
    let verdict = borrowed_verdict(&request, claim, base, size);
    let made = verdict.ok().map(|heap| {
        BufferObject::track(base, size, request.binds, request.flags, heap, false, true)
    });
    let verdict = match &made {
        None => verdict,
        Some(object) if !crate::bufobj::created_borrowed(object) => Err(LeftOut::Over),
        Some(object) => {
            crate::shadow::register_object(Arc::clone(object));
            verdict
        }
    };
    if let Err(out) = verdict {
        crate::bufobj::borrowed_out(out);
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::bufobj::seen::CreationVerdict as Shown;
        let shown = match verdict {
            Ok(heap) => Shown::InClass(heap),
            Err(out) => Shown::Excluded(out),
        };
        let named = made.as_deref().filter(|_| verdict.is_ok());
        crate::bufobj::seen::seen(base, size, true, shown, named);
    }
}

fn borrowed_verdict(
    request: &CreateArgs,
    claim: Claim,
    at: usize,
    bytes: usize,
) -> Result<ObjectHeap, LeftOut> {
    if claim != Claim::Open {
        return Err(LeftOut::Api);
    }
    let in_heap = crate::bufobj::decide(request.rule_bind(), request.flags, at, bytes)?;
    let overlaps = crate::shadow::meets_registered(at, bytes) || crate::bufobj::meets(at, bytes);
    if overlaps {
        Err(LeftOut::Over)
    } else {
        Ok(in_heap)
    }
}
