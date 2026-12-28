//! Readback objects end to end on the card (ignored without hardware), and
//! the stamp's seqlock under landings and uploads.

use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Dxgi;
use windows::Win32::{Foundation, System::Threading};
use windows::core::Interface;

use super::*;
use crate::barriers::{OwnWait, wait};
use crate::{copyback, hostmem, regions, wcheap};

/// Bytes in the guest object.
const OBJECT: usize = 0x1_0000;
/// Offset of its last word.
const LAST_WORD: usize = OBJECT - 4;
const FIRST_MARK: [u8; 4] = 0x1122_3344u32.to_le_bytes();
const LAST_MARK: [u8; 4] = 0x5566_7788u32.to_le_bytes();

/// A guest buffer on the Rust heap standing in for a coherent-heap
/// readback object.
struct FakeGuest {
    bytes: *mut [u8],
}

impl FakeGuest {
    fn new() -> FakeGuest {
        let fake = FakeGuest {
            bytes: Box::into_raw(vec![0u8; OBJECT].into_boxed_slice()),
        };
        // The coherent heap's reservation, without telling the process-wide
        // copier that this memory is committed for good.
        regions::reserved(fake.base(), OBJECT, 0x2000, 0x183, 0x22004, false);
        fake
    }

    fn ptr(&self) -> *mut u8 {
        self.bytes.cast()
    }

    fn base(&self) -> usize {
        self.ptr() as usize
    }

    fn set(&mut self, span: std::ops::Range<usize>, value: u8) {
        assert!(span.start <= span.end && span.end <= OBJECT);
        // SAFETY: the fixture owns OBJECT bytes and every guest access is on
        // this thread through this pointer.
        unsafe { self.ptr().add(span.start).write_bytes(value, span.len()) };
    }

    /// The title creates it with the readback mark and an unordered bind;
    /// its card copy.
    fn make(&self) -> Arc<Shadow> {
        let card = super::pins::taken_as_readback(self.base(), OBJECT);
        assert!(
            card.readback().is_some(),
            "the guest buffer was not taken as a readback object"
        );
        card
    }

    fn free(&self) {
        wcheap::released(self.base(), 2);
    }
}

impl Drop for FakeGuest {
    fn drop(&mut self) {
        self.free();
        // SAFETY: the box came from `Box::into_raw` in `new` and is still ours.
        drop(unsafe { Box::from_raw(self.bytes) });
    }
}

/// The layer's D3D12 host and a direct queue of the test's own on its
/// (hardware) adapter.
struct Rig {
    layer: &'static Host,
    queue: ID3D12CommandQueue,
}

impl Rig {
    fn new() -> Rig {
        let layer = crate::host::host().expect("Pegasus D3D12 host");
        let device = &layer.device;
        // SAFETY: plain queries and creation on the live device.
        let queue = unsafe {
            let dxgi: Dxgi::IDXGIFactory4 =
                Dxgi::CreateDXGIFactory2(Dxgi::DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let adapter: Dxgi::IDXGIAdapter1 =
                dxgi.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap();
            let about = adapter.GetDesc1().unwrap();
            assert_eq!(
                about.Flags & Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
                0,
                "a software adapter cannot run this test"
            );
            let named = String::from_utf16_lossy(&about.Description);
            eprintln!("D3D12 adapter: {}", named.trim_end_matches('\0'));
            let queue_desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            };
            device.CreateCommandQueue(&queue_desc).unwrap()
        };
        Rig { layer, queue }
    }

    /// Runs `work` on the queue and waits for it on a fence of its own.
    fn run(&self, work: &[Option<ID3D12CommandList>]) {
        let device = &self.layer.device;
        // SAFETY: every list is closed and the caller keeps it and what it
        // uses alive across the wait; the fence and event live to its end.
        unsafe {
            let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let wake = Threading::CreateEventW(None, false, false, None).unwrap();
            self.queue.ExecuteCommandLists(work);
            self.queue.Signal(&done, 1).unwrap();
            done.SetEventOnCompletion(1, wake).unwrap();
            let waited = Threading::WaitForSingleObject(wake, 10_000);
            Foundation::CloseHandle(wake).unwrap();
            assert_eq!(waited, Foundation::WAIT_OBJECT_0, "GPU readback fence wait");
            assert_eq!(done.GetCompletedValue(), 1);
            device.GetDeviceRemovedReason().unwrap();
        }
    }
}

fn staged(layer: &Host, contents: &[u8]) -> ID3D12Resource {
    let size = contents.len() as u64;
    let (buffer, at) = layer
        .upload_buffer(hostmem::HostPool::Upload, size)
        .expect("an upload buffer");
    // SAFETY: the upload buffer is mapped with `contents.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(contents.as_ptr(), at, contents.len());
        buffer.Unmap(0, None);
    }
    buffer
}

/// Fills the card copy with 0x11, then runs one list per entry of
/// `per_list`, each copying its `(offset, len)` spans of a marked payload
/// into the card copy and declaring them written, with the copy-back list
/// behind them. `between` runs after the card finished and before the
/// landing.
fn write_on_card(
    rig: &Rig,
    card: &Arc<Shadow>,
    per_list: &[&[(usize, usize)]],
    nth: u64,
    between: impl FnOnce(),
) {
    let layer = rig.layer;
    // The first fill is set up by the test, outside the submission under
    // test, which declares only what follows.
    let filler = staged(layer, &[0x11; OBJECT]);
    let first = layer.new_list().unwrap();
    // SAFETY: the list is open and both buffers are live with OBJECT bytes.
    unsafe {
        first
            .d3d_list()
            .CopyBufferRegion(&card.buffer, 0, &filler, 0, OBJECT as u64)
    };
    first.close();
    rig.run(&[Some(first.raw_d3d_list().cast().unwrap())]);

    let mut payload = [0x42u8; OBJECT];
    payload[..4].copy_from_slice(&FIRST_MARK);
    payload[LAST_WORD..].copy_from_slice(&LAST_MARK);
    let source = staged(layer, &payload);
    let guest = card.span().0;
    let mut lists: Vec<HostList> = Vec::new();
    for spans in per_list {
        let list = layer.new_list().unwrap();
        for &(offset, len) in *spans {
            // The list is open, both buffers outlive the submission and the
            // span lies inside both.
            let (at, bytes) = (offset as u64, len as u64);
            // SAFETY: as above.
            unsafe {
                list.d3d_list()
                    .CopyBufferRegion(&card.buffer, at, &source, at, bytes)
            };
            card.gpu_writes(&list, guest + at, bytes);
            wait(&list, OwnWait::BehindCopy);
        }
        list.close();
        lists.push(list);
    }
    let runs: Vec<&HostList> = lists.iter().collect();
    let behind =
        copyback::copy_list_behind(layer, &runs, nth, &mut Vec::new()).expect("readback commands");
    let mut work: Vec<Option<ID3D12CommandList>> = lists
        .iter()
        .map(|l| Some(l.raw_d3d_list().cast().unwrap()))
        .collect();
    work.push(Some(behind));
    rig.run(&work);
    between();
    // The copies ride on the last list's submission.
    let carrier = &lists[lists.len() - 1];
    carrier.land_readbacks_now_for_test();
}

/// The counters a case is judged by, in this order.
const WATCHED: [usize; 6] = [
    TRIP_BYTES,
    LANDING_BYTES,
    STAGING_MADE,
    TRIPS_SENT,
    LANDINGS,
    LANDED_DEAD,
];
const WATCHED_NAMES: [&str; 6] = [
    "COPY_BYTES",
    "LANDED_BYTES",
    "BUFFERS",
    "COPIES",
    "LANDED",
    "GONE",
];

fn watched() -> [u64; 6] {
    WATCHED.map(|cell| TALLY.get(cell))
}

/// Compares the guest bytes with `expected` and the counters' growth since
/// `baseline` with `growth`, noting any difference in `failures`.
fn judge_case(
    label: &str,
    guest: *const u8,
    expected: &[u8],
    baseline: [u64; 6],
    growth: [u64; 6],
    failures: &mut Vec<String>,
) {
    // SAFETY: the fixture's pointer, still OBJECT bytes; the landing ran on
    // this thread.
    let seen = unsafe { std::slice::from_raw_parts(guest, OBJECT) };
    let first_wrong = seen
        .iter()
        .zip(expected)
        .position(|(a, b)| a != b)
        .map(|i| (i, seen[i], expected[i]));
    let now = watched();
    let grew: [u64; 6] = std::array::from_fn(|i| now[i] - baseline[i]);
    let counted: Vec<String> = WATCHED_NAMES
        .iter()
        .zip(grew)
        .map(|(name, n)| format!("{name}={n}"))
        .collect();
    eprintln!(
        "{label}: {}, first differing byte={first_wrong:?}",
        counted.join(", ")
    );
    if first_wrong.is_some() || grew != growth {
        failures.push(format!(
            "{label}: first differing byte {first_wrong:?}; counters {grew:?}, expected {growth:?}"
        ));
    }
}

/// A read lock asks for a compare-only copy; it runs behind an empty list
/// and must leave the guest bytes alone and count one compare, `equal` or
/// not, with no ordinary copy.
#[cfg(feature = "diagnostics")]
fn compare_whole_object(
    rig: &Rig,
    object: &TrackedReadback,
    guest: *const u8,
    nth: u64,
    expect_equal: bool,
) {
    // SAFETY: the live guest object has OBJECT bytes and the landing runs on
    // this thread. Kept to check that the compare writes nothing.
    let untouched = unsafe { std::slice::from_raw_parts(guest, OBJECT) }.to_vec();
    let cells = [
        COMPARES_SENT,
        COMPARES_SAME,
        COMPARES_DIFFERENT,
        TRIP_BYTES,
        LANDING_BYTES,
    ];
    let before = cells.map(|cell| TALLY.get(cell));
    locked(object, true);
    let empty = rig.layer.new_list().unwrap();
    empty.close();
    let behind = copyback::copy_list_behind(rig.layer, &[&empty], nth, &mut Vec::new())
        .expect("a copy-back list for the compare");
    rig.run(&[Some(empty.d3d_list().cast().unwrap()), Some(behind)]);
    empty.land_readbacks_now_for_test();
    // SAFETY: as above, after the landing, through the same pointer.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(guest, OBJECT) },
        untouched
    );
    let grew: [u64; 5] = std::array::from_fn(|i| TALLY.get(cells[i]) - before[i]);
    let [_, same, differ, copied, landed] = grew;
    eprintln!(
        "full-object diagnostic compare: equal={same}, different={differ}, COPY_BYTES={copied}, LANDED_BYTES={landed}"
    );
    assert_eq!(
        grew,
        [1, u64::from(expect_equal), u64::from(!expect_equal), 0, 0]
    );
}

/// One round of the hardware test.
struct Round<'a> {
    label: &'a str,
    /// The spans each list writes, one entry per list.
    per_list: &'a [&'a [(usize, usize)]],
    /// The guest bytes after the landing.
    after_landing: &'a [u8],
    /// What the CPU overwrites between the card's work and the landing.
    cpu_span: std::ops::Range<usize>,
    /// Bytes the copy-back moves.
    copied: u64,
}

#[test]
#[ignore = "needs a hardware D3D12 adapter with enhanced barriers"]
fn written_ranges_land_in_guest_memory_on_the_card() {
    let _one = super::pins::hold();
    let rig = Rig::new();
    let mut object = FakeGuest::new();
    let guest = object.ptr().cast_const();
    let mut failures = Vec::new();

    // Only the two marked words land; the CPU's 0x7e in between stays.
    let mut marks_only = vec![0x7eu8; OBJECT];
    marks_only[..4].copy_from_slice(&FIRST_MARK);
    marks_only[LAST_WORD..].copy_from_slice(&LAST_MARK);
    // The first sixteen bytes land, joined from overlapping and adjacent spans.
    let mut first_sixteen = vec![0x7eu8; OBJECT];
    first_sixteen[..16].fill(0x42);
    first_sixteen[..4].copy_from_slice(&FIRST_MARK);

    let head = (0, 4);
    let tail = (LAST_WORD, 4);
    let one_list: &[&[(usize, usize)]] = &[&[tail, head]];
    let split_lists: &[&[(usize, usize)]] = &[&[head], &[tail]];
    let meeting: &[&[(usize, usize)]] = &[&[(4, 8), (0, 8)], &[(12, 4)]];
    let rounds = [
        Round {
            label: "two disjoint spans in one list",
            per_list: one_list,
            after_landing: &marks_only,
            cpu_span: 4..LAST_WORD,
            copied: 8,
        },
        Round {
            label: "two disjoint spans in two lists",
            per_list: split_lists,
            after_landing: &marks_only,
            cpu_span: 4..LAST_WORD,
            copied: 8,
        },
        Round {
            label: "overlapping and touching spans",
            per_list: meeting,
            after_landing: &first_sixteen,
            cpu_span: 16..OBJECT,
            copied: 16,
        },
    ];

    for (
        round,
        Round {
            label,
            per_list,
            after_landing,
            cpu_span,
            copied,
        },
    ) in rounds.into_iter().enumerate()
    {
        object.set(0..OBJECT, 0);
        let card = object.make();
        let rb = card.readback().unwrap();
        let turn = rb.left.turn.load(Relaxed);
        let before = watched();
        let nth = 2 * round as u64 + 1;
        write_on_card(&rig, &card, per_list, nth, || {
            assert_eq!(rb.trips.flying.lock().unwrap().len(), 1);
            object.set(cpu_span, 0x7e)
        });
        let growth = [copied, copied, 1, 1, 1, 0];
        judge_case(label, guest, after_landing, before, growth, &mut failures);
        assert!(rb.trips.flying.lock().unwrap().is_empty());
        assert_eq!(rb.trips.sends.load(Relaxed), 1);
        assert_eq!(rb.left.turn.load(Relaxed), turn + 2);
        // SAFETY: the landing is over and the pointer still has OBJECT bytes.
        let landed = unsafe { std::slice::from_raw_parts(guest, OBJECT) };
        assert_eq!(*rb.left.digest.lock().unwrap(), Some(digest_of(landed)));
        let this_frame = crate::frame::frame_index();
        assert_eq!(rb.trips.landed_after.load(Relaxed), this_frame + 1);
        #[cfg(feature = "diagnostics")]
        if round < 2 {
            object.set(4..LAST_WORD, 0x11);
            let unchanged = round == 0;
            if !unchanged {
                object.set(OBJECT / 2..OBJECT / 2 + 1, 0x7e);
            }
            compare_whole_object(&rig, rb, guest, nth + 1, unchanged);
        }
        object.free();
    }

    // The title frees the object and makes a new one at the same address
    // while a copy for the old one is still in flight: nothing lands.
    object.set(0..OBJECT, 0);
    let old_card = object.make();
    let old = old_card.readback().unwrap();
    let before = watched();
    let turn = old.left.turn.load(Relaxed);
    let mut new_card = None;
    write_on_card(&rig, &old_card, one_list, 7, || {
        assert_eq!(old.trips.flying.lock().unwrap().len(), 1);
        object.free();
        object.set(0..OBJECT, 0xa5);
        new_card = Some(object.make());
    });
    let new_card = new_card.unwrap();
    let new = new_card.readback().unwrap();
    assert_eq!(new.base, old.base);
    assert!(!Arc::ptr_eq(new, old));
    assert_eq!(new.trips.sends.load(Relaxed), 0);
    assert_eq!(new.trips.landed_after.load(Relaxed), 0);
    assert!(old.trips.flying.lock().unwrap().is_empty());
    assert_eq!(old.trips.sends.load(Relaxed), 1);
    assert_eq!(old.trips.landed_after.load(Relaxed), 0);
    assert_eq!(old.left.turn.load(Relaxed), turn);
    let nothing_lands = [8, 0, 1, 1, 0, 1];
    let label = "a late copy after the guest address was reused";
    judge_case(
        label,
        guest,
        &[0xa5; OBJECT],
        before,
        nothing_lands,
        &mut failures,
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An object over `bytes` whose stamp starts at their digest.
fn object_over(bytes: &[u8]) -> Arc<TrackedReadback> {
    let object = TrackedReadback::new(bytes.as_ptr() as usize, bytes.len(), true);
    object.left.seed(Some(*blake3::hash(bytes).as_bytes()));
    Arc::new(object)
}

fn digest_of(bytes: &[u8]) -> Digest {
    *blake3::hash(bytes).as_bytes()
}

#[test]
fn the_stamp_sees_cpu_writes_but_not_a_landing_during_the_look() {
    let mut bytes = vec![0x11u8; 4096];
    let rb = object_over(&bytes);

    // Unchanged bytes are the same, at turn 0.
    let at_start = digest_of(&bytes);
    assert_eq!(
        rb.left.judge(|| Some(digest_of(&bytes))),
        Verdict::Same(at_start, 0)
    );

    // A landing under way (odd turn): not judged.
    rb.left.landing_begins();
    assert_eq!(rb.left.judge(|| Some(digest_of(&bytes))), Verdict::Unsure);
    bytes.fill(0x22);
    let after_landing = digest_of(&bytes);
    rb.left.landing_ends(Some(after_landing));
    assert_eq!(
        rb.left.judge(|| Some(digest_of(&bytes))),
        Verdict::Same(after_landing, 2)
    );

    // A landing that completes between the look and the digest lookup must
    // read as not judged, never as a CPU write.
    let mut next = vec![0x33u8; 4096];
    let landed_next = digest_of(&next);
    let raced = rb.left.judge(|| {
        let looked = digest_of(&bytes);
        rb.left.landing_begins();
        rb.left.landing_ends(Some(landed_next));
        Some(looked)
    });
    assert_eq!(raced, Verdict::Unsure);

    // A real CPU write after that landing is a change.
    next[0] ^= 0xFF;
    let written = digest_of(&next);
    assert_eq!(
        rb.left.judge(|| Some(written)),
        Verdict::Changed {
            now: written,
            turn: 4,
            known: true
        }
    );
}

/// Spins until `ready` holds; fails after a minute so a broken handshake
/// cannot hang the run.
fn wait_until(what: &str, ready: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !ready() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        std::thread::yield_now();
    }
}

/// Two readers judge the guest bytes while the writer lands 20,000 times
/// and uploads every 16th: no verdict may ever call a landing a CPU write.
///
/// The readers and the writer meet at three points, so the result does not
/// depend on how the threads are scheduled: the writer starts landing once
/// both readers have judged once; it keeps landing past round 20,000 until
/// each reader has finished a few judge calls begun while it was landing
/// (each of them either reads the bytes or finds a landing under way); and
/// the readers stop only after each has finished a judge call begun after
/// the last landing, which reads the bytes at rest and must be `Same`. Without these, a loaded machine could run
/// the whole writer before a reader started, or stop the readers before any
/// of them saw the bytes at rest.
#[test]
fn racing_landings_and_uploads_never_look_like_a_cpu_write() {
    use std::sync::atomic::{AtomicU8, AtomicUsize};

    const BYTES: usize = 256;
    const READERS: usize = 2;
    const ROUNDS: u32 = 20_000;
    /// Judge calls each reader must finish while the writer is landing.
    const JUDGED_DURING: usize = 4;

    let guest: Arc<Vec<AtomicU8>> = Arc::new((0..BYTES).map(|_| AtomicU8::new(0)).collect());
    let rb = object_over(&[0u8; BYTES]);
    let quit = Arc::new(AtomicBool::new(false));
    let writer_done = Arc::new(AtomicBool::new(false));
    // Same, busy, changed.
    let tallies: Arc<[AtomicUsize; 3]> = Arc::new([const { AtomicUsize::new(0) }; 3]);
    // Per reader: judge calls finished, and those begun after the writer's
    // last landing.
    let finished: Arc<[AtomicUsize; READERS]> = Arc::new([const { AtomicUsize::new(0) }; READERS]);
    let at_rest: Arc<[AtomicUsize; READERS]> = Arc::new([const { AtomicUsize::new(0) }; READERS]);

    let mut readers = Vec::new();
    for me in 0..READERS {
        let (guest, rb, quit, tallies) = (guest.clone(), rb.clone(), quit.clone(), tallies.clone());
        let (writer_done, finished, at_rest) =
            (writer_done.clone(), finished.clone(), at_rest.clone());
        readers.push(std::thread::spawn(move || {
            let mut copy = [0u8; BYTES];
            while !quit.load(Ordering::Acquire) {
                let after_writer = writer_done.load(Ordering::Acquire);
                let verdict = rb.left.judge(|| {
                    for (to, from) in copy.iter_mut().zip(guest.iter()) {
                        *to = from.load(Relaxed);
                    }
                    Some(digest_of(&copy))
                });
                let slot = match verdict {
                    Verdict::Same(..) => 0,
                    Verdict::Unsure => 1,
                    Verdict::Changed { .. } => 2,
                };
                tallies[slot].fetch_add(1, Relaxed);
                finished[me].fetch_add(1, Ordering::Release);
                if after_writer {
                    at_rest[me].fetch_add(1, Ordering::Release);
                }
            }
        }));
    }
    let each_reader = |counts: &[AtomicUsize; READERS], least: [usize; READERS]| {
        (0..READERS).all(|r| counts[r].load(Ordering::Acquire) >= least[r])
    };

    wait_until("both readers to start", || {
        each_reader(&finished, [1; READERS])
    });
    // The call under way now may have begun before the first landing; every
    // one counted after it began while the writer was landing.
    let at_start: [usize; READERS] =
        std::array::from_fn(|r| finished[r].load(Ordering::Acquire) + 1 + JUDGED_DURING);

    let mut pattern = [0u8; BYTES];
    let mut round = 0u32;
    while round < ROUNDS || !each_reader(&finished, at_start) {
        round += 1;
        let value = (round & 0xFF) as u8;
        pattern.fill(value);
        let digest = digest_of(&pattern);
        rb.left.landing_begins();
        for cell in guest.iter() {
            cell.store(value, Relaxed);
        }
        rb.left.landing_ends(Some(digest));
        if round.is_multiple_of(16) {
            rb.left.uploaded(digest);
        }
    }

    writer_done.store(true, Ordering::Release);
    wait_until("each reader to look at the bytes at rest", || {
        each_reader(&at_rest, [1; READERS])
    });
    quit.store(true, Ordering::Release);
    for reader in readers {
        reader.join().unwrap();
    }

    let [same, busy, changed] = [0, 1, 2].map(|slot| tallies[slot].load(Relaxed));
    assert_eq!(
        changed, 0,
        "concurrent landings/uploads must never cause false CPU-write detections (equal={same}, not_judged={busy})"
    );
    assert!(same > 0, "no look was ever judged (not_judged={busy})");
}

/// `WrittenRanges::insert`'s joining, for every input including inverted ranges,
/// as the old code left it. Values from running the old code (debug and
/// release gave the same): an inverted range either goes in as it is or
/// panics, in some cases after overwriting the first range it met.
#[test]
fn joining_matches_the_old_code_on_inverted_ranges_too() {
    let three = [(10usize, 20usize), (30, 40), (50, 60)];
    let cases: [(&[(usize, usize)], (usize, usize), bool, &[(usize, usize)]); 12] = [
        (
            &three,
            (15, 5),
            false,
            &[(15, 5), (10, 20), (30, 40), (50, 60)],
        ),
        (&three, (35, 5), true, &three),
        (&three, (45, 25), true, &[(10, 20), (30, 40), (45, 25)]),
        (&three, (45, 15), true, &[(10, 20), (30, 40), (45, 20)]),
        (
            &three,
            (55, 35),
            false,
            &[(10, 20), (30, 40), (55, 35), (50, 60)],
        ),
        (&three, (65, 15), true, &three),
        (
            &three,
            (25, 22),
            false,
            &[(10, 20), (25, 22), (30, 40), (50, 60)],
        ),
        (
            &three,
            (0, 0),
            false,
            &[(0, 0), (10, 20), (30, 40), (50, 60)],
        ),
        (&three, (40, 30), false, &three),
        (&three, (60, 10), true, &[(10, 20), (30, 40), (50, 20)]),
        (&[], (9, 3), false, &[(9, 3)]),
        (&[(10, 20)], (30, 25), false, &[(10, 20), (30, 25)]),
    ];
    for (start, (lo, hi), panics, after) in cases {
        let mut ranges = start.to_vec();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            join_range(&mut ranges, lo, hi)
        }));
        assert_eq!(outcome.is_err(), panics, "{start:?} + ({lo}, {hi})");
        assert_eq!(ranges, after, "{start:?} + ({lo}, {hi})");
    }
}

#[test]
fn readback_enhanced_global_barrier_is_d3d12_legal_on_direct_and_compute() {
    let direct = readback_barrier(false);
    let compute = readback_barrier(true);
    assert!(
        direct.d3d12_takes(),
        "direct readback barrier must satisfy D3D12 rules"
    );
    assert!(
        compute.d3d12_takes(),
        "compute readback barrier must satisfy D3D12 rules"
    );
    assert_eq!(compute, direct.for_compute());
    assert_eq!(
        direct.parts(),
        (
            [
                crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_COPY,
                crate::barriers::SYNC_COPY,
            ],
            [
                crate::barriers::ACCESS_UNORDERED_ACCESS | crate::barriers::ACCESS_COPY_DEST,
                crate::barriers::ACCESS_COPY_SOURCE,
            ],
        )
    );
    let ([c_before, c_after], [a_before, a_after]) = compute.parts();
    assert_eq!(c_before & crate::barriers::SYNC_ALL_SHADING, 0);
    assert_ne!(c_before & crate::barriers::SYNC_COPY, 0);
    assert_eq!(c_after, crate::barriers::SYNC_COPY);
    assert_eq!(
        a_before,
        crate::barriers::ACCESS_UNORDERED_ACCESS | crate::barriers::ACCESS_COPY_DEST
    );
    assert_eq!(a_after, crate::barriers::ACCESS_COPY_SOURCE);
}
