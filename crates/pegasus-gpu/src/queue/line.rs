//! A queue's line: what it was given after a wait that is not met yet.
//!
//! On the console a queue that reaches a wait stops there and its later work
//! starts when the wait is met. Here each title queue keeps the work behind
//! its first unmet wait in a line, in the order it was given, and a pass
//! walks every queue with a line and sends work from the front for as long
//! as the wait at the front is met. Passes run wherever a wait may have
//! become met: after a submission and after a signal (a list's bottom-of-pipe
//! write may be the fence or memory value waited for), after the host lands
//! work, from the thread that watches memory values, and at every present,
//! which waits cleanly without forced bypass until all standing waits are met.
//!
//! Locks, always taken in this order: the pass lock ([`PASS`]), a queue's
//! line, the list of standing queues ([`STANDING`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, TryLockError};

use super::{Queue, queue};
use crate::host;
use crate::object::This;
use crate::submitzones::{self, Place};

/// Counts a use of `counter` and says whether it is among the first `few`:
/// for log lines that are worth seeing a few times, not every time.
pub(super) fn first_few(counter: &AtomicU64, few: u64) -> bool {
    counter.fetch_add(1, Ordering::Relaxed) < few
}

/// One thing in a queue's line.
pub(super) enum Pending {
    /// A wait for a fence (its address) to reach a value.
    Fence { fence: usize, value: u64 },
    /// A wait for a value in memory, from a list of a later part.
    Memory(crate::list::ValueWait),
    /// A part of a submission: the host sides moved out of the title's lists
    /// (which the title may reset meanwhile), the order they run in, and per
    /// host queue the fence value of the other work it must follow (the
    /// write that met a memory wait in front of it; 0 for none).
    Lists {
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        follows: [u64; 2],
    },
    /// A signal, made once everything in front of it has gone.
    Signal { fence: usize, value: u64 },
    /// A PIX marker, kept in its place among the queue's work.
    Mark(Mark),
}

/// A PIX marker a queue holds.
#[derive(Debug, PartialEq, Eq, Clone)]
pub(super) enum Mark {
    Point(String),
    Open(String),
    Close,
}

impl From<crate::pix::DecodedMarker> for Mark {
    fn from(decoded: crate::pix::DecodedMarker) -> Self {
        use crate::pix::EventKind;
        let name = decoded.name;
        match decoded.kind {
            EventKind::SetMarker => Mark::Point(name),
            EventKind::BeginEvent => Mark::Open(name),
            EventKind::EndEvent => Mark::Close,
        }
    }
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The queues with a line (their addresses). A queue is taken off this list
/// and freed only with this list's lock and [`PASS`] held (`release`), so
/// whoever reads a queue found here holds one of the two.
static STANDING: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Lock-free mirror of `STANDING.len()`, updated strictly under [`STANDING`]
/// lock with [`Ordering::SeqCst`] in every mutator so [`release_held`] and
/// [`release_at_present`] skip locking when no queue stands.
static STANDING_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Stack-inline capacity for snapshotting [`STANDING`] in [`run_lines`].
const INLINE_STANDING: usize = 8;

enum StandingSnapshot {
    Inline([usize; INLINE_STANDING], usize),
    Heap(Vec<usize>),
}

impl StandingSnapshot {
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline(buf, len) => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

fn snapshot_standing() -> StandingSnapshot {
    let standing = lock(&STANDING);
    let len = standing.len();
    if len <= INLINE_STANDING {
        let mut buf = [0usize; INLINE_STANDING];
        buf[..len].copy_from_slice(&standing);
        StandingSnapshot::Inline(buf, len)
    } else {
        StandingSnapshot::Heap(standing.clone())
    }
}

/// One pass at a time. A single queue's work would keep its order without
/// it: a pass holds the queue's line lock from taking a part off the front
/// until the part is sent. What needs the lock is the pass's last word on
/// whether a queue is left at an unmet memory value ([`at_memory`]): with
/// two passes at once an older "no" could overwrite a newer "yes" and the
/// watcher would sleep while a queue stands. The lock is held through the
/// whole pass, waits for the card included; narrowing it would free no one,
/// since every such wait inside a pass also holds the host's submission lock,
/// which anyone with work to send needs too.
static PASS: Mutex<()> = Mutex::new(());

/// Set by a pass that found [`PASS`] taken and returned instead of waiting;
/// whoever holds the lock looks again when its own pass is done.
static LOOK_AGAIN: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
pub(super) fn standing() -> MutexGuard<'static, Vec<usize>> {
    lock(&STANDING)
}

#[cfg(test)]
pub(super) fn standing_count() -> usize {
    STANDING_COUNT.load(Ordering::SeqCst)
}

/// Puts a queue on the list of standing queues, if it is not on it.
pub(super) fn stand(this: This) {
    let mut standing = lock(&STANDING);
    let at = this as usize;
    if !standing.contains(&at) {
        standing.push(at);
        STANDING_COUNT.store(standing.len(), Ordering::SeqCst);
    }
}

/// Removes `this` from [`STANDING`], updates [`STANDING_COUNT`], and returns
/// the guard so the caller can free the queue before releasing [`STANDING`].
pub(super) fn remove_standing(this: This) -> MutexGuard<'static, Vec<usize>> {
    let mut standing = lock(&STANDING);
    standing.retain(|&q| q != this as usize);
    STANDING_COUNT.store(standing.len(), Ordering::SeqCst);
    standing
}

/// Adds `pending()` to the back of the queue's line if it has one: whether
/// it did. A queue with an empty line (or no queue) takes nothing.
pub(super) fn join_if_standing(this: This, pending: impl FnOnce() -> Pending) -> bool {
    if this.is_null() {
        return false;
    }
    let mut line = lock(&queue(this).line);
    if line.is_empty() {
        return false;
    }
    line.push_back(pending());
    true
}

pub(super) fn look_again_asked() -> bool {
    LOOK_AGAIN.load(Ordering::SeqCst)
}

/// Who asks for a pass, for the count of time spent waiting for [`PASS`].
/// The order is the order of the frame-rate line's figures.
#[derive(Clone, Copy)]
pub(crate) enum PassReleaser {
    /// A title call on a queue: a submission, a wait, a release.
    QueueCall,
    /// A present of the title's.
    TitlePresent,
    /// A fence set at once by a signal (`crate::fence`), the title's own or
    /// a queue's with nothing in front of it.
    Fence,
    /// The host thread that looks at the lines after work lands.
    Helper,
    /// The thread that watches the memory value a queue stands at.
    Watcher,
}

/// Microseconds spent waiting for [`PASS`] since the frame-rate line last
/// took them, by [`PassReleaser`].
static PASS_WAITS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Takes [`PASS`] for `who`, counting the wait.
pub(super) fn take_pass(who: PassReleaser) -> MutexGuard<'static, ()> {
    let since = std::time::Instant::now();
    let guard = lock(&PASS);
    let waited = since.elapsed().as_micros() as u64;
    PASS_WAITS[who as usize].fetch_add(waited, Ordering::Relaxed);
    guard
}

/// The waits for the pass lock since the last call, by [`PassReleaser`], and
/// sets them back to zero (for the frame-rate line).
pub(crate) fn pass_waits() -> [u64; 5] {
    PASS_WAITS
        .each_ref()
        .map(|waited| waited.swap(0, Ordering::Relaxed))
}

/// Whether the last pass left a queue at a memory value not in memory, and
/// the condition the memory watcher sleeps on while none is.
static AT_MEMORY: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// How often the watcher reads the memory a queue stands at once the short
/// cooperative poll has not seen the value land.
const MEMORY_POLL: std::time::Duration = std::time::Duration::from_micros(100);
const MEMORY_SPIN_ITERS: u32 = 32;
const MEMORY_YIELD_ITERS: u32 = 2;

/// Short bounded cooperative poll before falling back to [`MEMORY_POLL`] sleep,
/// so CPU-written gate words wake in microseconds instead of waiting a full
/// Windows timer tick.
fn poll_front_memory_met() -> bool {
    if front_memory_met() {
        return true;
    }
    for _ in 0..MEMORY_SPIN_ITERS {
        std::hint::spin_loop();
        if front_memory_met() {
            return true;
        }
    }
    for _ in 0..MEMORY_YIELD_ITERS {
        std::thread::yield_now();
        if front_memory_met() {
            return true;
        }
    }
    false
}

/// Records what the last pass found, and starts the watcher the first time a
/// queue is left standing at a memory value.
fn at_memory(standing: bool) {
    let changed = {
        let mut said = lock(&AT_MEMORY.0);
        std::mem::replace(&mut *said, standing) != standing
    };
    if !changed || !standing {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let made = std::thread::Builder::new()
            .name("pegasus-memory-wait".into())
            .spawn(watch_memory);
        if let Err(error) = made {
            tracing::warn!(%error, "queues: could not start the thread that watches the memory values queues wait for");
        }
    });
    AT_MEMORY.1.notify_one();
}

/// The memory watcher. While a queue stands at a memory value it reads that
/// memory every [`MEMORY_POLL`] and asks for a pass once the value is there.
///
/// A wait for a memory value is the card's on the console: the queue goes on
/// when the value lands, whoever wrote it. Everything else that asks for a
/// pass is a call of the title's or a landing of the host's, and the title
/// stores one such value from its CPU (its CPU gate word, written by a job
/// nothing on the CPU waits for) with no call of ours after the store. Its
/// render thread then submits a synchronous texture read-back and spins on a
/// fence whose signal waits in the line behind that gate. Without this
/// thread no frame followed (five runs, the first frame of the world, at a
/// cap of 60).
fn watch_memory() {
    host::mark_frame_thread();
    loop {
        {
            let mut standing = lock(&AT_MEMORY.0);
            while !*standing {
                let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                standing = AT_MEMORY
                    .1
                    .wait(standing)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        if !poll_front_memory_met() {
            std::thread::sleep(MEMORY_POLL);
            continue;
        }
        static TIMES: AtomicU64 = AtomicU64::new(0);
        let times = TIMES.fetch_add(1, Ordering::Relaxed) + 1;
        if times <= 4 || times.is_power_of_two() {
            tracing::debug!(
                times,
                "queues: a memory value a queue waited for arrived with no call after it; a pass looks at the lines"
            );
        }
        let asker = PassReleaser::Watcher;
        release_held(asker);
        // If another thread held PASS (`WouldBlock`), avoid spinning while it finishes.
        if front_memory_met() {
            std::thread::sleep(MEMORY_POLL);
        }
    }
}

/// Whether some standing queue has a met memory wait at its front. Looks
/// without waiting for any lock: a lock someone holds means that someone is
/// looking already.
fn front_memory_met() -> bool {
    if STANDING_COUNT.load(Ordering::SeqCst) == 0 {
        return false;
    }
    let Ok(standing) = STANDING.try_lock() else {
        return false;
    };
    standing.iter().any(|&at| {
        // SAFETY: a queue on the list is alive; it is taken off it, under
        // this lock, before it is freed (`release`).
        let line = unsafe { &(*(at as *const Queue)).line };
        match line.try_lock() {
            Ok(line) => matches!(line.front(), Some(Pending::Memory(wait)) if wait.met()),
            Err(_) => false,
        }
    })
}

/// Whether a queue may pass a memory wait: the value is in memory, or (with
/// work sent to the card without waiting, `crate::host::sending_ahead`) it will be
/// once work in flight lands. If it may, per host queue the fence value of
/// the work whose bottom-of-pipe write meets it (0: none), which what stands
/// behind the wait must follow.
fn memory_met(gate: &crate::list::ValueWait) -> Option<[u64; 2]> {
    if gate.met() {
        Some([0; 2])
    } else if host::sending_ahead() {
        host::late_met(gate)
    } else {
        None
    }
}

/// What the front of a line allows.
enum Front {
    /// Nothing to take: the line is empty or its front waits.
    Stop,
    /// The front goes; for a met memory wait, the host fence values it must
    /// follow (if met by an in-flight write).
    Go(Option<[u64; 2]>),
}

/// Looks at a line's front. Unmet fence and memory waits always stop the line
/// (no forced bypass). Sets `at_memory` when the front is an unmet memory wait.
fn front(line: &VecDeque<Pending>, at_memory: &mut bool) -> Front {
    match line.front() {
        None => Front::Stop,
        Some(Pending::Fence { fence, value }) => {
            if crate::fence::value(*fence as This) >= *value {
                Front::Go(None)
            } else {
                Front::Stop
            }
        }
        Some(Pending::Memory(wait)) => {
            let met = memory_met(wait);
            if met.is_none() {
                *at_memory = true;
                Front::Stop
            } else {
                Front::Go(met)
            }
        }
        Some(_) => Front::Go(None),
    }
}

/// One pass: sends everything the lines allow, queue after queue, again
/// until a round moves nothing. `on_mark` gets the PIX markers taken off
/// the lines.
fn run_lines(on_mark: &mut impl FnMut(&Queue, Mark)) {
    let mut left_at_memory;
    loop {
        left_at_memory = false;
        let queues = snapshot_standing();
        let mut progressed = false;
        for &at in queues.as_slice() {
            // SAFETY: a queue on the list is alive; it is freed only with
            // [`PASS`] held, which every pass holds (`release`).
            let q = unsafe { &*(at as *const Queue) };
            let mut line = lock(&q.line);
            while let Front::Go(met) = front(&line, &mut left_at_memory) {
                let Some(taken) = line.pop_front() else {
                    break;
                };
                take(q, at, taken, met, &mut line, on_mark);
                progressed = true;
            }
            if line.is_empty() {
                let mut standing = lock(&STANDING);
                standing.retain(|&s| s != at);
                STANDING_COUNT.store(standing.len(), Ordering::SeqCst);
            }
        }
        if !progressed {
            break;
        }
    }
    at_memory(left_at_memory);
}

/// Does what the thing taken off the front of `q`'s line (`at`) asks.
fn take(
    q: &Queue,
    at: usize,
    taken: Pending,
    met: Option<[u64; 2]>,
    line: &mut VecDeque<Pending>,
    on_mark: &mut impl FnMut(&Queue, Mark),
) {
    match taken {
        Pending::Fence { .. } => {}
        Pending::Memory(_wait) => {
            // The part behind the wait follows the write that met it, on
            // whichever host queue that write is.
            if let Some(met) = met
                && let Some(Pending::Lists { follows, .. }) =
                    line.iter_mut().find(|p| matches!(p, Pending::Lists { .. }))
            {
                for (mine, theirs) in follows.iter_mut().zip(met) {
                    *mine = (*mine).max(theirs);
                }
            }
        }
        Pending::Lists {
            lists,
            order,
            follows,
        } => send_part(q, at, lists, order, follows, line),
        // Behind the work sent to the card without waiting, if there is any;
        // otherwise at once.
        Pending::Signal { fence, value } => {
            if !host::late_signal(fence, value) {
                crate::fence::set(fence as This, value);
            }
        }
        Pending::Mark(mark) => on_mark(q, mark),
    }
}

/// Sends a part of a submission taken off a line.
#[cfg_attr(not(feature = "diagnostics"), expect(unused_variables))]
fn send_part(
    q: &Queue,
    at: usize,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    follows: [u64; 2],
    line: &VecDeque<Pending>,
) {
    // Diagnostics: the fed heap's check names the lists of a part sent from
    // a line (`crate::heapfeed::Released`).
    #[cfg(feature = "diagnostics")]
    let _part = crate::heapfeed::Released::part();
    #[cfg(feature = "diagnostics")]
    {
        crate::capture::op(at, || {
            format!("RUN a part from the line, {} lists", order.len())
        });
        // The next part stands only at waits met already: the two could have
        // gone to the host as one submission.
        let waits = line
            .iter()
            .take_while(|p| matches!(p, Pending::Memory(_)))
            .count();
        let next_is_part = matches!(line.get(waits), Some(Pending::Lists { .. }));
        if waits > 0
            && next_is_part
            && line
                .iter()
                .take(waits)
                .all(|p| matches!(p, Pending::Memory(w) if w.met()))
        {
            crate::copystat::add(crate::copystat::C::PartsTogether, 1);
        }
    }
    if host::sending_ahead()
        && let Some(device) = host::host()
    {
        // Not waited for: the host keeps the lists until it settles them.
        device.execute_late(lists, order, crate::queues::for_kind(q.kind), follows);
    } else {
        let sent = {
            let runs: Vec<&host::HostList> = order.iter().map(|&n| lists[n].host()).collect();
            host::host().map(|device| device.execute_on(&runs, crate::queues::for_kind(q.kind)))
        };
        // They have run: their host lists can be used again.
        if sent.is_some() {
            crate::list::recycle(lists, &order);
        }
    }
}

/// The pass the code outside asks for, with markers sent to the host.
fn run_lines_sending() {
    run_lines(&mut super::send_mark);
}

/// A pass over the queues' lines, run where a wait may have become met:
/// after a signal and after a submission, never from inside one. `asker` says
/// who asks, for the count of waits for the pass lock.
///
/// With `PEGASUS_OPT_RELEASE_HELD` on (the default), a pass not asked for by a
/// fence signal or a present does not wait for another pass: it leaves
/// [`LOOK_AGAIN`] set and returns, and the pass holding the lock goes round
/// once more. Fence signals always wait, so no value a fence passes through is
/// missed, and presents always wait.
pub(crate) fn release_held(asker: PassReleaser) {
    if STANDING_COUNT.load(Ordering::SeqCst) == 0 {
        return;
    }
    let may_skip = crate::perf_flags::opt_release_held();
    let _zone = submitzones::enter(Place::Release);
    let must_wait = matches!(asker, PassReleaser::Fence | PassReleaser::TitlePresent);
    let mut pass = if may_skip && !must_wait {
        LOOK_AGAIN.store(true, Ordering::SeqCst);
        match PASS.try_lock() {
            Ok(mine) => mine,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        }
    } else {
        take_pass(asker)
    };
    loop {
        LOOK_AGAIN.store(false, Ordering::SeqCst);
        run_lines_sending();
        drop(pass);
        let go_round = crate::perf_flags::opt_release_held() && LOOK_AGAIN.load(Ordering::SeqCst);
        if !go_round {
            return;
        }
        pass = match PASS.try_lock() {
            Ok(mine) => mine,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
    }
}

/// The present's pass: drains standing queues faithfully without ever forcing
/// past an unmet `Pending::Fence` or `Pending::Memory` wait.
///
/// While any standing queue still waits, [`PASS`] is released between polls so
/// concurrent `Signal`, `release_held`, relay helper, and CPU write-back
/// threads can satisfy pending waits without deadlocking. Any queued async
/// submissions are also drained while unlocked so GPU-produced fences and
/// bottom-of-pipe writes complete and wake the relay.
pub(super) fn release_at_present() {
    if STANDING_COUNT.load(Ordering::SeqCst) == 0 {
        return;
    }
    let _zone = submitzones::enter(Place::Release);
    let mut waited_since: Option<std::time::Instant> = None;
    let mut stall_note: Option<crate::stall::WaitGuard> = None;
    let mut warned = false;
    let mut sleep_ticks: u32 = 0;
    loop {
        let pass = take_pass(PassReleaser::TitlePresent);
        LOOK_AGAIN.store(false, Ordering::SeqCst);
        run_lines_sending();
        let still_standing = STANDING_COUNT.load(Ordering::SeqCst) != 0;
        drop(pass);
        if !still_standing {
            drop(stall_note);
            if crate::perf_flags::opt_release_held() && LOOK_AGAIN.load(Ordering::SeqCst) {
                release_held(PassReleaser::TitlePresent);
            }
            return;
        }
        // PASS is unlocked here: flush buffered async submissions so GPU
        // producers can finish and land writes/signals while we wait.
        crate::pegasus_submit::drain();
        if stall_note.is_none() {
            stall_note = Some(crate::stall::doing(crate::stall::Doing::LineWait, 0));
        }
        let start = *waited_since.get_or_insert_with(std::time::Instant::now);
        let elapsed = start.elapsed();
        if elapsed < std::time::Duration::from_micros(50) {
            std::hint::spin_loop();
        } else if elapsed < std::time::Duration::from_micros(250) {
            std::thread::yield_now();
        } else {
            sleep_ticks = sleep_ticks.wrapping_add(1);
            // Poll device health every ~50 ms so a TDR/device-removed never hangs Present.
            if sleep_ticks.is_multiple_of(250)
                && let Some(h) = host::host_if_made()
                // SAFETY: plain device-removal status query.
                && unsafe { h.device.GetDeviceRemovedReason() }.is_err()
            {
                host::end_on_gpu_failure(format_args!(
                    "host GPU device removed while present waited on standing queue(s)"
                ));
            }
            if !warned && elapsed >= std::time::Duration::from_secs(5) {
                warned = true;
                tracing::warn!(
                    elapsed_ms = elapsed.as_millis() as u64,
                    queues = ?standing_report(),
                    "queues: present is still waiting for unmet queue wait(s)"
                );
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
}

/// For the stall report (`crate::stall`): per standing queue, its kind, what
/// its line stands at (with the value there now), and what is behind that. A
/// title thread waiting for a fence whose signal is in a line, before the
/// present that would force the line, waits for good (the title's
/// synchronous texture read-back did, in three runs). Takes no lock that is
/// held: says so instead.
pub(crate) fn standing_report() -> Vec<String> {
    let Ok(standing) = STANDING.try_lock() else {
        return vec!["queues: someone holds the list of standing queues".to_string()];
    };
    standing
        .iter()
        .map(|&at| {
            // SAFETY: a queue on the list is alive (see `front_memory_met`).
            let q = unsafe { &*(at as *const Queue) };
            match q.line.try_lock() {
                Ok(line) => describe_line(at, q.kind, &line),
                Err(_) => format!("queue {at:#x} kind {}: someone holds its line", q.kind),
            }
        })
        .collect()
}

fn fence_text(fence: usize, value: u64) -> String {
    let now = crate::fence::value(fence as This);
    format!("fence {fence:#x} to {value} (at {now})")
}

fn describe_line(at: usize, kind: u32, line: &VecDeque<Pending>) -> String {
    let front = match line.front() {
        None => String::from("an empty line"),
        Some(Pending::Fence { fence, value }) => {
            format!("a wait for {}", fence_text(*fence, *value))
        }
        Some(Pending::Memory(wait)) => format!("{wait:?} (memory holds {:?})", wait.current_word()),
        Some(Pending::Lists { order, .. }) => format!("a part of {} lists", order.len()),
        Some(Pending::Signal { fence, value }) => {
            format!("a signal of {}", fence_text(*fence, *value))
        }
        Some(Pending::Mark(Mark::Point(name))) => format!("a PIX marker ({name})"),
        Some(Pending::Mark(Mark::Open(name))) => format!("a PIX event ({name})"),
        Some(Pending::Mark(Mark::Close)) => "the end of a PIX event".to_string(),
    };
    let mut counts = [0usize; 4];
    let mut signals = Vec::new();
    for p in line {
        match p {
            Pending::Fence { .. } => counts[0] += 1,
            Pending::Memory(_) => counts[1] += 1,
            Pending::Lists { .. } => counts[2] += 1,
            Pending::Signal { fence, value } => {
                counts[3] += 1;
                if signals.len() < 4 {
                    signals.push(fence_text(*fence, *value));
                }
            }
            Pending::Mark(_) => {}
        }
    }
    let [fences, memory, parts, signal_count] = counts;
    format!(
        "queue {at:#x} kind {kind} stands at {front}; its line holds {fences} fence waits, {memory} memory waits, \
         {parts} parts and {signal_count} signals {signals:?}"
    )
}

#[cfg(test)]
pub(super) fn run_lines_with(mut on_mark: impl FnMut(&Queue, Mark)) {
    run_lines(&mut on_mark);
}
