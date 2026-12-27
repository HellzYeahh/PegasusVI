//! Keeping host objects alive until the card is done with them.
//!
//! The title lets go of textures, and descriptor slots drop their old
//! resources, from its own threads while a host submission may still be
//! running on the card. Freeing such an object at once is a GPU page fault
//! (a device hang), so [`retire`] holds it until every submission that may
//! use it has finished, and drops it at once only when none can.
//!
//! Submissions are numbered: [`STARTED`] counts those begun, [`FINISHED`]
//! is the number up to which they have finished. An object let go of while
//! submission `n` is the newest begun waits for `FINISHED >= n`.
//!
//! The delicate part is the stretch between a submitter's entry and its
//! number: `Host::submit` and `Host::execute_own` start using host objects
//! before `STARTED` moves. Every submitter therefore registers first, in one
//! atomic word ([`ENTRY`]) that also counts retirers dropping objects
//! inline, so that:
//!
//! - a retirer drops inline only while no submitter is registered and
//!   every started submission has finished, and keeps new submitters out
//!   until the drop is over (the idle gate);
//! - an object let go of while a registered submitter has no number yet
//!   is held in the [`Window`] under that submitter's token, and is
//!   stamped with the submission number once every submitter registered
//!   up to that token has its number (or has given up).
//!
//! Each registration takes a token (a counter in the same word), so a
//! retirer can tell which registrations it has to wait for without
//! scanning anything.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Submissions begun so far.
pub(super) static STARTED: AtomicU64 = AtomicU64::new(0);
/// The number up to which submissions have finished (waited for or landed).
pub(super) static FINISHED: AtomicU64 = AtomicU64::new(0);

/// Taken by the protocol tests here (which now work on a private copy of
/// the state, see `Books`) and by the removal report's test in
/// `removal_tests.rs`, which reads [`STARTED`] and [`FINISHED`] for an
/// exact value: those tests run one at a time.
#[cfg(test)]
pub(super) static NUMBERS_IN_TEST: Mutex<()> = Mutex::new(());

/// Objects dropped at once (nothing was running) and objects held for a
/// submission, since the start: for the removal report.
pub(super) static RETIREMENTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const DROPPED_AT_ONCE: usize = 0;
const HELD: usize = 1;

/// The registration word. From the low bit up: the last token handed out
/// (40 bits), the number of registered submitters (12 bits) and the depth
/// of nested inline drops holding the idle gate (12 bits).
static ENTRY: AtomicU64 = AtomicU64::new(0);

const TOKEN_BITS: u32 = 40;
const FIELD_BITS: u32 = 12;
const GATE_SHIFT: u32 = TOKEN_BITS + FIELD_BITS;
const TOKENS: u64 = (1 << TOKEN_BITS) - 1;
const FIELD_MAX: u64 = (1 << FIELD_BITS) - 1;
const ONE_SUBMITTER: u64 = 1 << TOKEN_BITS;
const ONE_GATE: u64 = 1 << GATE_SHIFT;
const _: () = assert!(GATE_SHIFT + FIELD_BITS == 64);

/// One reading of [`ENTRY`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct Word(u64);

impl Word {
    fn read() -> Word {
        Word(entry_cell().load(Ordering::SeqCst))
    }

    fn token(self) -> u64 {
        self.0 & TOKENS
    }

    fn submitters(self) -> u64 {
        (self.0 >> TOKEN_BITS) & FIELD_MAX
    }

    fn gates(self) -> u64 {
        self.0 >> GATE_SHIFT
    }

    /// The word without the gate depth: what changes when a submitter
    /// registers or leaves.
    fn registration(self) -> u64 {
        self.0 & !(FIELD_MAX << GATE_SHIFT)
    }

    /// Replaces the word with `self + add` if it still reads `self`.
    fn advance(self, add: u64) -> bool {
        entry_cell()
            .compare_exchange(self.0, self.0 + add, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }
}

/// An object to be dropped later, on whichever thread finishes the
/// submission it waits for.
pub(super) struct Retired(#[allow(dead_code)] pub(super) Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them; each is dropped once.
unsafe impl Send for Retired {}

/// An object whose drop only releases memory or COM references (upload
/// buffers, shadows), never anything with side effects such as
/// `rt::Reshow`. These may be dropped on the reaper thread.
pub(super) struct Released {
    bytes: usize,
    #[allow(dead_code)]
    object: Box<dyn std::any::Any + Send>,
}

/// Objects waiting for a submission number to finish.
static PARKED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
static PARKED_RELEASE: Mutex<Vec<(u64, Released)>> = Mutex::new(Vec::new());
/// How many objects [`PARKED`] and [`PARKED_RELEASE`] hold together,
/// changed under their locks, so that [`retire_backlog`] can say 0
/// without locking when nothing waits.
static WAITING: AtomicUsize = AtomicUsize::new(0);

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Registered submitters and the objects held for them.
struct Window {
    /// Tokens of submitters registered and not yet numbered or gone.
    entered: Vec<u64>,
    /// Every token up to this one is numbered or gone.
    settled: u64,
    /// Tokens numbered or gone past a gap in `settled`.
    settled_early: Vec<u64>,
    /// Objects held for a token, by kind.
    held: Vec<(u64, Retired)>,
    held_release: Vec<(u64, Released)>,
}

/// Objects whose token has settled, ready to be stamped.
#[derive(Default)]
struct Settled {
    kept: Vec<Retired>,
    released: Vec<Released>,
}

impl Settled {
    fn is_empty(&self) -> bool {
        self.kept.is_empty() && self.released.is_empty()
    }
}

impl Window {
    const fn new() -> Window {
        Window {
            entered: Vec::new(),
            settled: 0,
            settled_early: Vec::new(),
            held: Vec::new(),
            held_release: Vec::new(),
        }
    }

    /// The submitter with `token` has its number, or has given up.
    fn settle(&mut self, token: u64) {
        if let Some(at) = self.entered.iter().position(|&t| t == token) {
            self.entered.swap_remove(at);
        }
        if token <= self.settled {
            return;
        }
        self.settled_early.push(token);
        while let Some(at) = self
            .settled_early
            .iter()
            .position(|&t| t == self.settled + 1)
        {
            self.settled_early.swap_remove(at);
            self.settled += 1;
        }
    }

    /// Takes the held objects whose token has settled.
    fn take_ready(&mut self) -> Settled {
        let upto = self.settled;
        let due = if self.held.is_empty() {
            Vec::new()
        } else {
            self.held
                .extract_if(.., |(token, _)| *token <= upto)
                .map(|(_, object)| object)
                .collect()
        };
        let released = if self.held_release.is_empty() {
            Vec::new()
        } else {
            self.held_release
                .extract_if(.., |(token, _)| *token <= upto)
                .map(|(_, object)| object)
                .collect()
        };
        Settled {
            kept: due,
            released,
        }
    }
}

static WINDOW: Mutex<Window> = Mutex::new(Window::new());

/// Each piece of the protocol's state is reached through one of these. In
/// the library each is just its static. Under test, a thread that has
/// entered a private set of state ([`Books`]) reaches that set instead, so
/// a protocol test can set the numbers and reset the word without touching
/// what threads of other tests (the texture reader, which retires late) are
/// using at the same moment.
macro_rules! state_cell {
    ($cell:ident: $kind:ty = $global:ident) => {
        #[cfg(not(test))]
        #[inline(always)]
        fn $cell() -> &'static $kind {
            &$global
        }

        #[cfg(test)]
        fn $cell() -> &'static $kind {
            match Books::current() {
                Some(own) => &own.$cell,
                None => &$global,
            }
        }
    };
}

state_cell!(started_cell: AtomicU64 = STARTED);
state_cell!(finished_cell: AtomicU64 = FINISHED);
state_cell!(entry_cell: AtomicU64 = ENTRY);
state_cell!(window_cell: Mutex<Window> = WINDOW);
state_cell!(parked_cell: Mutex<Vec<(u64, Retired)>> = PARKED);
state_cell!(released_cell: Mutex<Vec<(u64, Released)>> = PARKED_RELEASE);
state_cell!(waiting_cell: AtomicUsize = WAITING);

/// A private copy of the protocol's state, for the tests of this module.
/// It is made per test and never freed (a few hundred bytes each), so the
/// threads of a test can hold it as `'static`.
#[cfg(test)]
struct Books {
    started_cell: AtomicU64,
    finished_cell: AtomicU64,
    entry_cell: AtomicU64,
    window_cell: Mutex<Window>,
    parked_cell: Mutex<Vec<(u64, Retired)>>,
    released_cell: Mutex<Vec<(u64, Released)>>,
    waiting_cell: AtomicUsize,
}

#[cfg(test)]
thread_local! {
    static OWN_BOOKS: std::cell::Cell<Option<&'static Books>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
impl Books {
    /// A fresh set with these submission numbers, nobody registered.
    fn open(started: u64, finished: u64) -> &'static Books {
        Box::leak(Box::new(Books {
            started_cell: AtomicU64::new(started),
            finished_cell: AtomicU64::new(finished),
            entry_cell: AtomicU64::new(0),
            window_cell: Mutex::new(Window::new()),
            parked_cell: Mutex::new(Vec::new()),
            released_cell: Mutex::new(Vec::new()),
            waiting_cell: AtomicUsize::new(0),
        }))
    }

    /// The set this thread uses, if not the process-wide one.
    fn current() -> Option<&'static Books> {
        OWN_BOOKS.with(|own| own.get())
    }

    /// Makes this thread use `books` (`None`: the process-wide state), and
    /// says what it used before.
    fn enter(books: Option<&'static Books>) -> Option<&'static Books> {
        OWN_BOOKS.with(|own| own.replace(books))
    }
}

/// The idle gate, held while a retirer drops an object inline. Released
/// on drop, so a panicking drop releases it too.
struct IdleGate;

impl Drop for IdleGate {
    fn drop(&mut self) {
        entry_cell().fetch_sub(ONE_GATE, Ordering::SeqCst);
    }
}

impl IdleGate {
    /// The gate, if nothing can be using host objects now.
    ///
    /// All of this is `SeqCst`. The gate is taken only while no submitter
    /// is registered. A submitter that has left did so after moving
    /// `STARTED` (or after giving up without submitting), so the check of
    /// `STARTED` against `FINISHED` after taking the gate sees it. While
    /// the gate is held no submitter can register, so `STARTED` cannot move
    /// and nothing new can start using host objects until the drop is over.
    /// The gate nests, so a drop that retires further objects does not wait
    /// on itself.
    fn try_enter() -> Option<IdleGate> {
        if in_flight() {
            return None;
        }
        let gate = loop {
            let now = Word::read();
            if now.submitters() != 0 || now.gates() >= FIELD_MAX {
                return None;
            }
            #[cfg(test)]
            pause::reached_idle_check();
            if now.advance(ONE_GATE) {
                break IdleGate;
            }
            std::hint::spin_loop();
        };
        (!in_flight()).then_some(gate)
    }
}

/// The last submission number handed out, read in the protocol's order.
fn newest_started() -> u64 {
    started_cell().load(Ordering::SeqCst)
}

/// Whether a started submission has not finished, read in that order.
fn in_flight() -> bool {
    started_cell().load(Ordering::SeqCst) > finished_cell().load(Ordering::SeqCst)
}

/// Leaves the registered count when dropped.
struct Leave;

impl Drop for Leave {
    fn drop(&mut self) {
        entry_cell().fetch_sub(ONE_SUBMITTER, Ordering::SeqCst);
    }
}

/// A registered submitter. [`Registration::start`] gives it its submission
/// number; dropped without that (an error, a panic), it gives up and what
/// was held for it moves on.
pub(super) struct Registration {
    ticket: Option<u64>,
}

/// Registers a submitter, waiting while an inline drop holds the gate (or,
/// never in practice, while 4095 submitters are registered).
pub(super) fn enter_submit_guard() -> Registration {
    let mut patience = 64u32;
    let ticket = loop {
        let now = Word::read();
        let wait = now.gates() != 0 || now.submitters() >= FIELD_MAX;
        if wait {
            #[cfg(test)]
            if now.gates() != 0 {
                pause::reached(pause::Stage::GateHeld);
            }
            if patience > 0 {
                patience -= 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            continue;
        }
        assert!(
            now.token() < TOKENS,
            "the submission registration tokens ran out"
        );
        if now.advance(ONE_SUBMITTER + 1) {
            break now.token() + 1;
        }
        std::hint::spin_loop();
    };
    let entered = Registration {
        ticket: Some(ticket),
    };
    #[cfg(test)]
    pause::reached(pause::Stage::BeforeWindowLock);
    let mut window = locked(window_cell());
    #[cfg(test)]
    pause::reached(pause::Stage::WindowLocked);
    window.entered.push(ticket);
    #[cfg(test)]
    pause::reached(pause::Stage::Listed);
    drop(window);
    entered
}

impl Registration {
    /// Takes the next submission number, and stamps with it what was held
    /// for submitters up to this one.
    pub(super) fn advance_started(mut self) -> u64 {
        let ticket = self.ticket.take().expect("a submitter is numbered once");
        let _leave = Leave;
        let (number, due) = {
            let mut window = locked(window_cell());
            let number = 1 + started_cell().fetch_add(1, Ordering::SeqCst);
            window.settle(ticket);
            (number, window.take_ready())
        };
        stamp_ready(number, due);
        number
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket.take() else {
            return;
        };
        let _leave = Leave;
        let (newest, due) = {
            let mut window = locked(window_cell());
            window.settle(ticket);
            (newest_started(), window.take_ready())
        };
        if due.is_empty() {
            return;
        }
        if newest > finished_cell().load(Ordering::SeqCst) {
            stamp_ready(newest, due);
        } else {
            drop(due);
        }
    }
}

/// Parks `ready` to wait for submission `stamp`, or drops it if that has
/// finished already (it may have while this thread was preempted).
fn stamp_ready(number: u64, due: Settled) {
    park_all(parked_cell(), number, due.kept);
    park_all(released_cell(), number, due.released);
}

fn park_all<X>(queue: &Mutex<Vec<(u64, X)>>, number: u64, group: Vec<X>) {
    if group.is_empty() {
        return;
    }
    let too_late = {
        let mut parked = locked(queue);
        if number > finished_cell().load(Ordering::SeqCst) {
            let count = group.len();
            parked.extend(group.into_iter().map(|object| (number, object)));
            waiting_cell().fetch_add(count, Ordering::SeqCst);
            Vec::new()
        } else {
            group
        }
    };
    drop(too_late);
}

fn dropped_at_once<T>(object: T) {
    RETIREMENTS[DROPPED_AT_ONCE].fetch_add(1, Ordering::Relaxed);
    drop(object);
}

/// The common path of [`retire`] and [`retire_for_reaper`]: `wrap` makes the
/// stored form, only when the object is kept; `held` picks the window's
/// list for it.
fn retire_into<T, X>(
    thing: T,
    wrap: impl FnOnce(T) -> X,
    queue: &Mutex<Vec<(u64, X)>>,
    held: fn(&mut Window) -> &mut Vec<(u64, X)>,
) {
    #[cfg(test)]
    pause::reached_retire();
    if let Some(_gate) = IdleGate::try_enter() {
        dropped_at_once(thing);
        return;
    }
    let newest = {
        let mut window = locked(window_cell());
        // Read under the window's lock: a submitter registered with this
        // token or below and not yet settled has not taken its number.
        let last_token = Word::read().token();
        if last_token > window.settled {
            RETIREMENTS[HELD].fetch_add(1, Ordering::Relaxed);
            held(&mut window).push((last_token, wrap(thing)));
            return;
        }
        newest_started()
    };
    if newest <= finished_cell().load(Ordering::SeqCst) {
        dropped_at_once(thing);
        return;
    }
    let finished_meanwhile = {
        let mut parked = locked(queue);
        if newest > finished_cell().load(Ordering::SeqCst) {
            RETIREMENTS[HELD].fetch_add(1, Ordering::Relaxed);
            parked.push((newest, wrap(thing)));
            waiting_cell().fetch_add(1, Ordering::SeqCst);
            None
        } else {
            Some(thing)
        }
    };
    if let Some(late) = finished_meanwhile {
        dropped_at_once(late);
    }
}

/// Drops `value` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(value: T) {
    retire_into(
        value,
        |boxed| Retired(Box::new(boxed)),
        parked_cell(),
        |window| &mut window.held,
    );
}

/// [`retire`] for an object of `bytes` bytes whose drop only frees memory
/// or COM references: once due, it may be dropped on the reaper thread.
pub(crate) fn retire_for_reaper<T: Send + 'static>(bytes: usize, value: T) {
    let wrap = |inner: T| Released {
        bytes,
        object: Box::new(inner),
    };
    retire_into(value, wrap, released_cell(), |window| {
        &mut window.held_release
    });
}

/// Most bytes the reaper may have queued; past that, drops happen inline.
const REAPER_BUDGET: usize = 64 * 1024 * 1024;
/// Bytes handed to the reaper and not yet dropped (approximately).
static REAPER_QUEUED: AtomicUsize = AtomicUsize::new(0);

type ReaperBatch = (usize, Vec<(u64, Released)>);

static REAPER_CHANNEL: OnceLock<Option<std::sync::mpsc::SyncSender<ReaperBatch>>> = OnceLock::new();

/// The reaper's channel: a thread below normal priority that drops what
/// it is sent. `None` if the thread could not start.
fn reaper() -> Option<&'static std::sync::mpsc::SyncSender<ReaperBatch>> {
    let channel = REAPER_CHANNEL.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::sync_channel::<ReaperBatch>(64);
        let spawned = std::thread::Builder::new()
            .name("pegasus-reaper".into())
            .spawn(move || {
                #[cfg(windows)]
                {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: this thread's own pseudo handle.
                    let _ = unsafe {
                        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)
                    };
                }
                for (bytes, batch) in receive.iter() {
                    drop(batch);
                    if bytes != 0 {
                        REAPER_QUEUED.fetch_sub(bytes, Ordering::Relaxed);
                    }
                }
            });
        spawned.ok().map(|_| send)
    });
    channel.as_ref()
}

/// Synchronously drains any in-flight batches queued on the background `pegasus-reaper`
/// thread so no COM references (e.g. swap-chain back buffers or command allocators) linger
/// asynchronously across `ResizeBuffers` or swap-chain recreation. No-op if the reaper
/// thread has never been started.
pub(crate) fn flush_reaper() {
    let Some(Some(channel)) = REAPER_CHANNEL.get() else {
        return;
    };
    struct Barrier(Option<std::sync::mpsc::SyncSender<()>>);
    impl Drop for Barrier {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
    let sentinel = Released {
        bytes: 0,
        object: Box::new(Barrier(Some(tx))),
    };
    if channel.send((0, vec![(0, sentinel)])).is_ok() {
        let _ = rx.recv_timeout(std::time::Duration::from_secs(2));
    }
}

/// Hands `what` (of `bytes` bytes, made into a batch by `batch`) to the
/// reaper when `PEGASUS_OPT_RELEASE_HELD` is on and the reaper's budget has
/// room; otherwise, or if the channel is full, drops it here.
fn reap<B>(bytes: usize, what: B, batch: impl FnOnce(B) -> Vec<(u64, Released)>) {
    let wanted = crate::perf_flags::opt_release_held();
    if wanted
        && bytes <= REAPER_BUDGET
        && let Some(channel) = reaper()
    {
        let before = REAPER_QUEUED.fetch_add(bytes, Ordering::Relaxed);
        if before.saturating_add(bytes) <= REAPER_BUDGET {
            if let Err(refused) = channel.try_send((bytes, batch(what))) {
                let (refused_bytes, refused_batch) = match refused {
                    std::sync::mpsc::TrySendError::Full(sent) => sent,
                    std::sync::mpsc::TrySendError::Disconnected(sent) => sent,
                };
                if refused_bytes != 0 {
                    REAPER_QUEUED.fetch_sub(refused_bytes, Ordering::Relaxed);
                }
                drop(refused_batch);
            }
            return;
        }
        REAPER_QUEUED.fetch_sub(bytes, Ordering::Relaxed);
    }
    drop(what);
}

/// Takes from `queue` what waited for submissions up to `finished`.
fn take_due<X>(queue: &Mutex<Vec<(u64, X)>>, finished: u64) -> Vec<(u64, X)> {
    let mut parked = locked(queue);
    if parked.is_empty() {
        return Vec::new();
    }
    let expired: Vec<(u64, X)> = parked
        .extract_if(.., |(stamp, _)| *stamp <= finished)
        .collect();
    if !expired.is_empty() {
        waiting_cell().fetch_sub(expired.len(), Ordering::SeqCst);
    }
    expired
}

/// Drops what waited for submissions up to `finished`. Retired objects
/// (which may run completion work such as `rt::Reshow`) are dropped here
/// before returning; release-only ones may go to the reaper.
pub(super) fn bury(finished: u64) {
    drop(take_due(parked_cell(), finished));
    let released = take_due(released_cell(), finished);
    if released.is_empty() {
        return;
    }
    let bytes = released
        .iter()
        .fold(0usize, |sum, (_, entry)| sum.saturating_add(entry.bytes));
    reap(bytes, released, |batch| batch);
}

/// Drops a release-only object that is already due, on the reaper thread
/// when that is on and within budget.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, value: T) {
    reap(bytes, value, |due| {
        vec![(
            0,
            Released {
                bytes,
                object: Box::new(due),
            },
        )]
    });
}

/// For the memory line (`crate::shadow::log_memory_line`): objects waiting for
/// a submission to finish, parked or held for a registered submitter.
///
/// Without a lock when nothing waits: if no submitter is registered both
/// before and after reading [`WAITING`] as 0, and no registration happened
/// in between (same token), the window and anything on its way out of it
/// were empty when 0 was read. The gate depth is left out of that
/// comparison, so inline drops do not force the locked path.
pub(crate) fn retire_backlog() -> usize {
    let seen = Word::read();
    let unchanged = || Word::read().registration() == seen.registration();
    if seen.submitters() == 0 && waiting_cell().load(Ordering::SeqCst) == 0 && unchanged() {
        return 0;
    }
    let held = if seen.submitters() == 0 && unchanged() {
        0
    } else {
        let window = locked(window_cell());
        window.held.len() + window.held_release.len()
    };
    let parked = locked(parked_cell()).len();
    let parked_release = locked(released_cell()).len();
    parked + parked_release + held
}

/// The count of submissions begun and the number up to which they have
/// finished. Something noted with the first is no longer used by the card
/// once the second reaches it.
pub(crate) fn submission_marks() -> (u64, u64) {
    (started_through(), finished_through())
}

/// The number of the last submission finished.
pub(crate) fn finished_through() -> u64 {
    finished_cell().load(Ordering::Acquire)
}

/// The number of the last submission begun.
pub(crate) fn started_through() -> u64 {
    started_cell().load(Ordering::Acquire)
}

/// Points where a test can pause a thread inside the protocol, to force
/// the interleavings that matter. Each pause runs once.
#[cfg(test)]
pub(super) mod pause {
    use std::cell::Cell;

    /// Where a registering submitter is.
    #[derive(Debug, Clone, Copy, Eq, PartialEq)]
    pub(crate) enum Stage {
        /// Waiting because an inline drop holds the gate.
        GateHeld,
        /// Registered in the word, before locking the window.
        BeforeWindowLock,
        /// Holding the window's lock, before listing its token.
        WindowLocked,
        /// Its token listed, still holding the lock.
        Listed,
    }

    type Action = Box<dyn FnOnce()>;

    thread_local! {
        static AT_STAGE: Cell<Option<(Stage, Action)>> = const { Cell::new(None) };
        static AT_RETIRE: Cell<Option<Action>> = const { Cell::new(None) };
        static AT_IDLE_CHECK: Cell<Option<Action>> = const { Cell::new(None) };
    }

    /// Runs `action` when this thread's next registration reaches `stage`.
    pub(crate) fn at_stage(stage: Stage, action: impl FnOnce() + 'static) {
        AT_STAGE.with(|slot| slot.set(Some((stage, Box::new(action)))));
    }

    /// Runs `action` as this thread's next retire begins.
    pub(crate) fn at_retire(action: impl FnOnce() + 'static) {
        AT_RETIRE.with(|slot| slot.set(Some(Box::new(action))));
    }

    /// Runs `action` when this thread's next idle-gate attempt has seen no
    /// submitter registered, before it takes the gate.
    pub(crate) fn at_idle_check(action: impl FnOnce() + 'static) {
        AT_IDLE_CHECK.with(|slot| slot.set(Some(Box::new(action))));
    }

    pub(crate) fn forget_all() {
        AT_STAGE.with(|slot| drop(slot.take()));
        AT_RETIRE.with(|slot| drop(slot.take()));
        AT_IDLE_CHECK.with(|slot| drop(slot.take()));
    }

    pub(super) fn reached(stage: Stage) {
        let Some((wanted, action)) = AT_STAGE.with(|slot| slot.take()) else {
            return;
        };
        if wanted != stage {
            AT_STAGE.with(|slot| slot.set(Some((wanted, action))));
            return;
        }
        action();
    }

    pub(super) fn reached_retire() {
        if let Some(action) = AT_RETIRE.with(|slot| slot.take()) {
            action();
        }
    }

    pub(super) fn reached_idle_check() {
        if let Some(action) = AT_IDLE_CHECK.with(|slot| slot.take()) {
            action();
        }
    }
}

#[cfg(test)]
#[path = "retirement_tests.rs"]
mod protocol_tests;
