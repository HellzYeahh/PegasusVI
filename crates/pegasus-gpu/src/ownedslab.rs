//! Places GPU-owned shadow copies in fresh 16 MiB default heaps, front to back.
//!
//! Shadow buffers whose memory is owned by the GPU outside the title's alias
//! pool expect freshly zeroed backing memory (matching `CreateCommittedResource`).
//! To avoid per-buffer kernel creation stalls during frame resets and scene
//! transitions, copies up to `1 MiB` are bump-placed monotonically inside
//! fresh `16 MiB` `D3D12_HEAP_TYPE_DEFAULT` slabs (each byte range placed at
//! most once, preserving D3D12's zero-initialized heap guarantee).
//!
//! Because a single surviving copy keeps its backing slab alive via
//! `crate::poolheap::hold`, new slab creation is strictly capped at
//! `kept_slab_bytes + SLAB_BYTES <= 2 * (live_copy_bytes + req_bytes) + HEADROOM_BYTES`.
//! Once exceeded, allocations fall back cleanly to standalone committed buffers.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use windows::Win32::Graphics::Direct3D12 as d3d;
use windows::Win32::Graphics::Direct3D12::ID3D12Heap;

const SLAB_BYTES: u64 = 16 << 20;
const MAX_PLACED_COPY: u64 = 1 << 20;
const BUFFER_ALIGN: u64 = 64 << 10;
const HEADROOM_BYTES: u64 = 64 << 20;

#[derive(Default)]
struct SlabBudget {
    live_bytes: AtomicU64,
    kept_slab_bytes: AtomicU64,
}

static GLOBAL_BUDGET: SlabBudget = SlabBudget {
    live_bytes: AtomicU64::new(0),
    kept_slab_bytes: AtomicU64::new(0),
};

struct SlabLifetime {
    budget: &'static SlabBudget,
}

impl Drop for SlabLifetime {
    fn drop(&mut self) {
        self.budget
            .kept_slab_bytes
            .fetch_sub(SLAB_BYTES, Ordering::Relaxed);
    }
}

/// Accounting guard held by each slab-placed GPU-owned shadow copy.
///
/// Tracks the copy's live byte footprint and retains a shared handle on its
/// slab's lifetime token until the shadow copy is retired and dropped.
pub(crate) struct Placed {
    slab_token: Arc<SlabLifetime>,
    aligned_bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.slab_token
            .budget
            .live_bytes
            .fetch_sub(self.aligned_bytes, Ordering::Relaxed);
    }
}

#[inline]
fn bump_fit(cursor: u64, size: u64) -> Option<(u64, u64)> {
    let aligned_off = cursor.checked_next_multiple_of(BUFFER_ALIGN)?;
    let aligned_sz = size.checked_next_multiple_of(BUFFER_ALIGN)?;
    let next_cursor = aligned_off.checked_add(aligned_sz)?;
    if next_cursor <= SLAB_BYTES {
        Some((aligned_off, next_cursor))
    } else {
        None
    }
}

#[inline]
fn within_slab_budget(live: u64, kept: u64, incoming: u64, headroom: u64) -> bool {
    let projected_kept = kept.saturating_add(SLAB_BYTES);
    let cap = live
        .saturating_add(incoming)
        .saturating_mul(2)
        .saturating_add(headroom);
    projected_kept <= cap
}

/// The slab new copies go into: its heap, the first unused offset, and the
/// token every copy placed in it shares.
struct ActiveSlab<H> {
    memory: H,
    next_free: u64,
    token: Arc<SlabLifetime>,
}

struct SlabAllocator<H> {
    budget: &'static SlabBudget,
    active: Option<ActiveSlab<H>>,
}

impl<H: Clone> SlabAllocator<H> {
    const fn new(budget: &'static SlabBudget) -> Self {
        Self {
            budget,
            active: None,
        }
    }

    fn allocate(
        &mut self,
        req_bytes: u64,
        create_heap: impl FnOnce() -> Option<H>,
    ) -> Option<(H, u64, Placed)> {
        if req_bytes == 0 || req_bytes > MAX_PLACED_COPY {
            return None;
        }
        let aligned = req_bytes.next_multiple_of(BUFFER_ALIGN);
        if let Some(slab) = self.active.as_mut() {
            if let Some((offset, next_cursor)) = bump_fit(slab.next_free, aligned) {
                slab.next_free = next_cursor;
                self.budget.live_bytes.fetch_add(aligned, Ordering::Relaxed);
                let token = Placed {
                    slab_token: Arc::clone(&slab.token),
                    aligned_bytes: aligned,
                };
                return Some((slab.memory.clone(), offset, token));
            }
        }

        // Retire the exhausted active slab; live placed resources keep the COM heap alive.
        self.active = None;
        let cur_live = self.budget.live_bytes.load(Ordering::Relaxed);
        let cur_kept = self.budget.kept_slab_bytes.load(Ordering::Relaxed);
        let headroom = if crate::resident::is_active() {
            crate::resident::owned_slab_headroom()
        } else {
            HEADROOM_BYTES
        };
        if !within_slab_budget(cur_live, cur_kept, aligned, headroom) {
            return None;
        }

        let heap = create_heap()?;
        let (offset, next_cursor) = bump_fit(0, aligned)?;
        self.budget
            .kept_slab_bytes
            .fetch_add(SLAB_BYTES, Ordering::Relaxed);
        self.budget.live_bytes.fetch_add(aligned, Ordering::Relaxed);

        let token = Arc::new(SlabLifetime {
            budget: self.budget,
        });
        let ticket = Placed {
            slab_token: Arc::clone(&token),
            aligned_bytes: aligned,
        };
        self.active = Some(ActiveSlab {
            memory: heap.clone(),
            next_free: next_cursor,
            token,
        });
        Some((heap, offset, ticket))
    }
}

static SLABS: Mutex<SlabAllocator<ID3D12Heap>> = Mutex::new(SlabAllocator::new(&GLOBAL_BUDGET));

/// Reserves a fresh zeroed offset inside a shared `16 MiB` default heap for a
/// GPU-owned copy of `byte_size` bytes, or returns `None` to commit standalone.
pub(crate) fn place(byte_size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    let mut slabs = SLABS.lock().unwrap_or_else(|poison| poison.into_inner());
    slabs.allocate(byte_size, create_default_slab)
}

fn create_default_slab() -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = d3d::D3D12_HEAP_DESC {
        SizeInBytes: SLAB_BYTES,
        Properties: d3d::D3D12_HEAP_PROPERTIES {
            Type: d3d::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: d3d::D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: live device and 16 MiB buffer-only default heap descriptor.
    let hr = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(created) = hr.as_ref().ok().and(heap) else {
        static WARN_ONCE: std::sync::Once = std::sync::Once::new();
        WARN_ONCE.call_once(|| {
            tracing::warn!(
                error = ?hr.err(),
                "ownedslab: CreateHeap(16MiB) failed; committing owned copies standalone (logged once)"
            );
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::HostPool::Copies, &created);
    crate::host::name(&created, || String::from("pegasus owned-copy slab"));
    tracing::debug!(
        live_mb = GLOBAL_BUDGET.live_bytes.load(Ordering::Relaxed) >> 20,
        kept_mb = (GLOBAL_BUDGET.kept_slab_bytes.load(Ordering::Relaxed) + SLAB_BYTES) >> 20,
        "ownedslab: created 16 MiB default slab"
    );
    Some(created)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn fresh_budget() -> &'static SlabBudget {
        Box::leak(Box::new(SlabBudget::default()))
    }

    #[test]
    fn copies_go_front_to_back_on_64_kib_and_overflow_asks_for_a_new_slab() {
        let align = BUFFER_ALIGN;
        let cases = [
            ((0, 1), Some((0, align))),
            ((align, 2 * align), Some((align, 3 * align))),
            ((align, 3 * align), Some((align, 4 * align))),
            ((align + 1, align), Some((2 * align, 3 * align))),
            ((align + 7, align), Some((2 * align, 3 * align))),
            (
                (SLAB_BYTES - align, align),
                Some((SLAB_BYTES - align, SLAB_BYTES)),
            ),
            ((SLAB_BYTES - align, align + 1), None),
            ((SLAB_BYTES, 1), None),
            ((u64::MAX - 1, align), None),
            ((u64::MAX - 16, align), None),
        ];
        for ((cursor, size), want) in cases {
            assert_eq!(
                bump_fit(cursor, size),
                want,
                "cursor {cursor:#x}, size {size:#x}"
            );
        }
    }

    #[test]
    fn the_largest_placed_copy_fits_a_fresh_slab_many_times() {
        const { assert!(MAX_PLACED_COPY <= SLAB_BYTES / 16) };
        assert_eq!(bump_fit(0, MAX_PLACED_COPY), Some((0, MAX_PLACED_COPY)));
    }

    #[test]
    fn live_and_kept_bytes_follow_the_copies_and_the_slab() {
        for first_size in [1u64, 512] {
            let budget = fresh_budget();
            let mut slabs = SlabAllocator::<u32>::new(budget);
            let live = || budget.live_bytes.load(Ordering::Relaxed);
            let kept = || budget.kept_slab_bytes.load(Ordering::Relaxed);

            let one = slabs
                .allocate(first_size, || Some(42))
                .expect("first copy fits");
            let two = slabs
                .allocate(BUFFER_ALIGN + 1, || unreachable!("the slab has room"))
                .expect("second copy fits");
            assert_eq!([one.0, two.0], [42, 42]);
            assert_eq!([one.1, two.1], [0, BUFFER_ALIGN]);
            assert_eq!((live(), kept()), (3 * BUFFER_ALIGN, SLAB_BYTES));

            assert!(
                slabs
                    .allocate(MAX_PLACED_COPY + 1, || unreachable!())
                    .is_none()
            );
            drop((one, two));
            assert_eq!(live(), 0);
            // The slab being filled is still kept until it is replaced.
            assert_eq!(kept(), SLAB_BYTES);
            slabs.active = None;
            assert_eq!(kept(), 0);
        }
    }

    /// Places `steps` copies of 64 KiB; copy `n` is let go `life(n)` copies
    /// later, or never for `None`. After every step the slabs kept must stay
    /// within twice the most bytes ever alive plus the headroom and one slab.
    /// Returns (placed, committed alone, slab bytes kept at the end).
    fn churn(steps: u32, lifetime: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64) {
        let budget = fresh_budget();
        let mut slabs = SlabAllocator::<u32>::new(budget);
        let mut due: BTreeMap<u32, Vec<Placed>> = BTreeMap::new();
        let mut never_freed: Vec<Placed> = Vec::new();
        let (mut placed_here, mut alone, mut most_alive) = (0u32, 0u32, 0u64);

        for n in 0..steps {
            due.remove(&n);
            if let Some((_, _, ticket)) = slabs.allocate(BUFFER_ALIGN, || Some(n)) {
                placed_here += 1;
                match lifetime(n) {
                    Some(after) => due.entry(n + after.max(1)).or_default().push(ticket),
                    None => never_freed.push(ticket),
                }
            } else {
                alone += 1;
            }
            let alive = budget.live_bytes.load(Ordering::Relaxed);
            let held = budget.kept_slab_bytes.load(Ordering::Relaxed);
            most_alive = most_alive.max(alive);
            assert!(
                held <= 2 * most_alive + HEADROOM_BYTES + SLAB_BYTES,
                "step {n}: {held} kept, at most {most_alive} alive"
            );
        }
        (
            placed_here,
            alone,
            budget.kept_slab_bytes.load(Ordering::Relaxed),
        )
    }

    #[test]
    fn short_lived_copies_are_all_placed_in_a_few_slabs() {
        for (steps, base, spread) in [(200_000u32, 200u32, 300u32), (120_000, 150, 250)] {
            let (placed, alone, kept) = churn(steps, |n| Some(base + n % spread));
            assert_eq!((placed, alone), (steps, 0));
            assert!(kept <= 3 * SLAB_BYTES, "{kept} kept");
        }
    }

    #[test]
    fn spread_lifetimes_place_or_commit_every_copy() {
        for (steps, longest) in [(200_000u32, 100_000u32), (120_000, 80_000)] {
            let (placed, alone, _) =
                churn(steps, |n| Some(n.wrapping_mul(2_654_435_761) % longest));
            assert_eq!(placed + alone, steps);
        }
    }

    #[test]
    fn copies_kept_for_good_push_the_rest_to_their_own_buffers() {
        for (steps, life) in [(200_000u32, 300u32), (120_000, 250)] {
            let (placed, alone, _) = churn(steps, |n| (n % 7 != 0).then_some(life));
            assert!(placed > 0 && alone > 0, "placed {placed}, alone {alone}");
        }
    }
}
