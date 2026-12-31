//! Bringing a mirrored copy up to date from title memory.
//!
//! Each copy keeps a page book (`copied`): per 64 KiB page of title memory,
//! the write-watch stamp at which the page was last taken whole, 0 if never.
//! A refresh asks the watch (`crate::watch::writes`) which pages the title
//! wrote and when, takes the pages written after their stamp, and stamps
//! the pages it took whole. Bytes of a page outside the asked range are not
//! taken, so such a page keeps its old stamp and is looked at again. Memory
//! the watch cannot answer for is taken whole every time.
//!
//! Declared ranges (shaders may be writing them) are never refreshed: the
//! refresh works on the gaps between them, and [`Shadow::merge_under_writes`]
//! puts in only the bytes the title changed there.
//!
//! The only store into the copy on this path is `crate::host::copy_mapped`;
//! the copy is never read here (it may be write-combined card memory).

use std::sync::atomic::Ordering;

#[cfg(feature = "diagnostics")]
use super::GAPS;
use super::bytes::changed_runs;
use super::facts::tally;
use super::spans::{joined, outside};
use super::{MERGE_SETTLES, MERGED, NOT_WATCHED, Shadow};
use crate::{regions::ReadReason, watch::PAGE};

/// The watch answered for the copy's memory at least once.
const WATCHED: u8 = 1;

/// Maximum retained capacity for per-thread refresh scratch vectors.
const REFRESH_SCRATCH_MAX_CAP: usize = 4096;

thread_local! {
    /// Reused buffer for `watch::writes_into` / `watch::asked_into` page stamps.
    static WATCH_SCRATCH: std::cell::RefCell<Vec<(usize, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Reused buffer for `ClwbShadowState::drain_for_update` dirty byte spans.
    static CLWB_DIRTY_SCRATCH: std::cell::RefCell<Vec<(usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn return_scratch<T>(
    slot: &'static std::thread::LocalKey<std::cell::RefCell<Vec<T>>>,
    mut buf: Vec<T>,
) {
    buf.clear();
    if buf.capacity() > REFRESH_SCRATCH_MAX_CAP {
        buf.shrink_to(REFRESH_SCRATCH_MAX_CAP);
    }
    slot.with(|cell| {
        let mut kept = cell.borrow_mut();
        if buf.capacity() > kept.capacity() {
            *kept = buf;
        }
    });
}

/// Why [`Shadow::stale_why`] says a refresh would leave title bytes behind.
const UNWATCHED: usize = 0;
const NOT_ASKED: usize = 1;
const WRITTEN: usize = 2;

/// Whether `page`, last written at `stamp`, is newer than what the page
/// book (whose entry 0 is page `first_page`) says the copy took. A page the
/// book does not hold, or that was never taken whole, counts as newer.
fn behind(book: &[u64], first_page: usize, page: usize, stamp: u64) -> bool {
    page >= first_page
        && book
            .get(page - first_page)
            .is_none_or(|&taken| taken == 0 || stamp > taken)
}

/// Evaluates [`Shadow::stale_why`] across `declared` byte spans, clipping each
/// span through `direct_native::clip_watch_ask_span(..., false, ...)` so partial
/// GPU-owned / readback overlaps match `ask_watch` and `ask_once` without
/// spurious `NOT_ASKED` settles.
fn stale_why_over_declared(
    declared: &[(usize, usize)],
    book: &[u64],
    book_base: usize,
    written: &mut Vec<(usize, u64)>,
    mut asked_into: impl FnMut(usize, usize, &mut Vec<(usize, u64)>) -> Option<u64>,
) -> Option<usize> {
    let mut sub_spans = Vec::new();
    for &(lo, hi) in declared {
        sub_spans.clear();
        crate::direct_native::clip_watch_ask_span(lo, hi, false, &mut sub_spans);
        if sub_spans.is_empty() {
            continue;
        }
        for &(sub_lo, sub_hi) in &sub_spans {
            if asked_into(sub_lo, sub_hi, written).is_none() {
                return Some(NOT_ASKED);
            }
            if written
                .iter()
                .any(|&(page, stamp)| behind(book, book_base, page, stamp))
            {
                return Some(WRITTEN);
            }
        }
    }
    None
}

/// What became of one page in [`Shadow::merge_under_writes`].
enum PageMerge {
    /// Title memory was not there; the page is looked at next time.
    NotThere,
    /// The title's changes are in.
    Done,
    /// The caller has to settle the flights instead.
    Settle,
}

impl Shadow {
    /// At submission: takes from title memory what changed in `len` bytes
    /// at `address` since they were last taken (all of them where the
    /// memory is not watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _profiled = pegasus_tracy::zone_fine!("mirror: bring a range up to date");
        // Memory the GPU owns: the copy is where its bytes live.
        if !self.mirrored() {
            return 0;
        }
        let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::ShadowRefresh);
        let Some((from, to)) = self.clip(address, address + len) else {
            return 0;
        };
        // Short-circuit redundant watch/refresh on ranges provably GPU-owned / non-CPU-writable
        // (`regions::owned`, `heapfeed`, `pieces`, or authoritative `NativeResourceBook`
        // `GpuOnly`/`Readback` + host readback shelves), never skipping mirrored CPU writes.
        if crate::direct_native::watch_exempt(from, to) {
            crate::native_book::note_watch_bypassed();
            return 0;
        }
        let mut excluded = self.declared_over(from, to, true);
        // Exclude provably GPU-owned / non-CPU-writable sub-ranges inside mirrored/loose
        // windows (`regions::owned` alias pool + taken WC-heap buffers, authoritative
        // `NativeResourceBook` `GpuOnly`/`Readback` sub-spans, `heapfeed`, and `pieces`)
        // before `GetWriteWatch` / `PAGE_READONLY` VEH guards ever run.
        if crate::direct_native::watch_diet_active() {
            let mut gpu_holes = Vec::new();
            crate::direct_native::collect_gpu_exempt_subranges(from, to, &mut gpu_holes);
            if !gpu_holes.is_empty() {
                crate::native_book::note_watch_bypassed();
                excluded.extend(gpu_holes);
                excluded = joined(excluded);
            }
        } else if crate::regions::touches_taken(from, to - from) {
            let taken = crate::regions::taken_ranges_meeting(from, to - from);
            if !taken.is_empty() {
                excluded.extend(taken);
                excluded = joined(excluded);
            }
        }
        // Diagnostics: the bytes left to shader writes (`crate::askwhy`), and
        // the write-combined heap's bytes asked about (`crate::wcheap`).
        #[cfg(feature = "diagnostics")]
        {
            if !excluded.is_empty() && crate::askwhy::on() {
                let free: usize = outside(from, to, excluded.clone())
                    .iter()
                    .map(|r| r.1 - r.0)
                    .sum();
                crate::askwhy::busy(to - from - free);
            }
            let in_wc_heap = crate::regions::meets_wc_heap(from, to - from);
            in_wc_heap.then(|| {
                crate::wcheap::refresh(&self.finals, &outside(from, to, excluded.clone()))
            });
        }
        // Final ranges (`crate::finals`) are taken once per generation and
        // never asked about.
        if excluded.is_empty() {
            if crate::finals::touches(from, to)
                && let Some(taken) = self.refresh_with_finals(&[(from, to)])
            {
                return taken;
            }
            return self.update_free(from, to);
        }
        // Each gap between excluded ranges on its own: in the world most
        // submissions have some, and taking the gaps whole cost about a
        // second a frame.
        let gaps = outside(from, to, excluded);
        if gaps.is_empty() {
            return 0;
        }
        if crate::finals::touches(from, to)
            && let Some(taken) = self.refresh_with_finals(&gaps)
        {
            return taken;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(&GAPS[0], 1);
            tally(&GAPS[1], gaps.len() as u64);
        }
        gaps.into_iter()
            .map(|(lo, hi)| self.update_free(lo, hi))
            .sum()
    }

    /// [`Shadow::update`] of `gaps` (ascending, apart, free of declared
    /// ranges) when final ranges may lie there (`crate::finals::refresh_finals`):
    /// a final part the copy does not hold at its generation is taken, the
    /// others are left alone, and what is not final is refreshed by the
    /// page book ([`Shadow::refresh_plain`]). `None`, with nothing done, when
    /// no final range meets any gap.
    fn refresh_with_finals(&self, gaps: &[(usize, usize)]) -> Option<usize> {
        let mut met_final = false;
        let mut taken = 0;
        // What is not final, each with the gap it came from.
        let mut plain: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &gap in gaps {
            let take_final = |lo: usize, hi: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(lo, hi, ReadReason::FinalRange);
                let copied = self.copy(lo, hi);
                self.maybe_reclaim_wc_final(lo, hi, copied);
                copied
            };
            match crate::finals::refresh_finals(
                &self.finals,
                gap.0,
                gap.1,
                crate::finals::RefreshPath::SubmitRefresh,
                take_final,
            ) {
                None => plain.push((gap.0, gap.1, gap)),
                Some((rest, bytes)) => {
                    met_final = true;
                    taken += bytes;
                    plain.extend(rest.into_iter().map(|(a, b)| (a, b, gap)));
                }
            }
        }
        if !met_final {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        Self::said_final(gaps, &plain);
        Some(taken + self.refresh_plain(&plain))
    }

    /// Reclaims redundant DDR5 pages of an immutable `FinalKind::WriteCombined` buffer once its
    /// entire span has been uploaded into a permanent, non-evictable VRAM copy.
    ///
    /// Never touches `Shadow::fed`, loose evictable windows, writable/pending-write buffers, or
    /// non-VRAM copies.
    fn maybe_reclaim_wc_final(&self, lo: usize, hi: usize, copied: usize) {
        const MIN_WC_RECLAIM_BYTES: usize = 64 << 10;
        if copied < MIN_WC_RECLAIM_BYTES
            || hi.saturating_sub(lo) < MIN_WC_RECLAIM_BYTES
            || !crate::perf_flags::opt_uma_reclaim()
        {
            return;
        }
        if self.heap_fed
            || self.window
            || self.writes_pending()
            || !(self.carded() || self.bar_mapped)
        {
            return;
        }
        // Only reclaim when this permanent buffer Shadow covers the full range being copied
        // and the range belongs to an immutable Write-Combined final allocation.
        if lo as u64 != self.start || (hi - lo) as u64 != self.len {
            return;
        }
        if !crate::finals::in_class(crate::finals::FinalKind::WriteCombined, lo) {
            return;
        }
        if self.bar_mapped {
            crate::bar_memory::flush_wc();
        }
        let candidate = crate::uma_reclaim::ReclaimCandidate {
            base: lo,
            len: hi - lo,
            class: crate::uma_reclaim::AssetClass::WriteCombinedStatic,
            writable: false,
            shadow_fed: self.heap_fed,
            cpu_read_needed: false,
            window_evictable: self.window,
        };
        crate::uma_reclaim::enqueue_wc_reclaim(candidate);
    }

    /// Diagnostics (`crate::askwhy`): the bytes of `gaps` that were final.
    #[cfg(feature = "diagnostics")]
    fn said_final(gaps: &[(usize, usize)], plain: &[(usize, usize, (usize, usize))]) {
        if !crate::askwhy::on() {
            return;
        }
        let asked: usize = gaps.iter().map(|g| g.1 - g.0).sum();
        let not_final: usize = plain.iter().map(|p| p.1 - p.0).sum();
        crate::askwhy::finals(asked - not_final);
    }

    /// Refreshes `pieces` (ascending, apart, each with its gap of
    /// [`Shadow::update`]) where the rest of their gaps is final and just
    /// taken. Neighbouring pieces of one gap whose pages meet or touch are
    /// answered by one ask of the watch; a final range covering a whole page
    /// between two pieces keeps them apart, so its pages are never asked
    /// about. A page is stamped when its gap holds all of the page that is
    /// in the copy: the bytes outside the pieces are final and current.
    fn refresh_plain(&self, parts: &[(usize, usize, (usize, usize))]) -> usize {
        if let Some(clwb) = self.clwb.as_ref().filter(|_| self.clwb_covered()) {
            return parts
                .iter()
                .map(|&(a, b, _)| self.refresh_clwb_gap(clwb, a, b))
                .sum();
        }
        let mut total = 0;
        let mut rest = parts;
        while let Some(&(_, _, gap)) = rest.first() {
            let mut count = 1;
            while let Some(&(next, _, its_gap)) = rest.get(count) {
                let reach = (rest[count - 1].1 - 1) / PAGE + 1;
                if its_gap != gap || next / PAGE > reach {
                    break;
                }
                count += 1;
            }
            let group: Vec<(usize, usize)> = rest[..count].iter().map(|p| (p.0, p.1)).collect();
            // An unanswered ask leaves each piece to its own refresh, which
            // looks at the watched flag again: another thread's refresh of
            // this copy may have had an answer from the watch meanwhile.
            total += self
                .refresh_group(&group, gap)
                .unwrap_or_else(|| group.iter().map(|&(a, b)| self.update_free(a, b)).sum());
            rest = &rest[count..];
        }
        total
    }

    /// [`Shadow::update`] of `[from, to)`, inside the copy and free of
    /// declared ranges.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if let Some(clwb) = self.clwb.as_ref().filter(|_| self.clwb_covered()) {
            return self.refresh_clwb_gap(clwb, from, to);
        }
        self.refresh_group(&[(from, to)], (from, to))
            .unwrap_or_else(|| self.take_whole(from, to))
    }

    /// Pass 29C-1 exact-dirty-range refresh for a `CLWB`-covered shadow:
    /// drains only uninitialized 64 KiB pages and exact coalesced `clwb` dirty
    /// byte spans inside `[from, to)`, bypassing `GetWriteWatch` and
    /// `PAGE_READONLY` VEH guards. Supports both ReBAR `GPU_UPLOAD` (write-only
    /// BAR with one coalesced `_mm_sfence()`) and non-ReBAR (`L0 SHARED` /
    /// `Card` copy-queue staging).
    fn refresh_clwb_gap(
        &self,
        clwb: &super::clwb::ClwbShadowState,
        from: usize,
        to: usize,
    ) -> usize {
        let mut dirty_spans =
            CLWB_DIRTY_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        dirty_spans.clear();
        clwb.drain_for_update(from, to, &mut dirty_spans);
        let mut copied = 0usize;
        if !dirty_spans.is_empty() {
            if self.bar_mapped {
                for &(a, b) in &dirty_spans {
                    copied += self.copy_bar_no_sfence(a, b);
                }
                if copied > 0 {
                    crate::bar_memory::flush_wc();
                }
            } else {
                for &(a, b) in &dirty_spans {
                    copied += self.copy(a, b);
                }
            }
            clwb.note_copied(copied);
        }
        return_scratch(&CLWB_DIRTY_SCRATCH, dirty_spans);
        // Optional self-healing verification oracle (`PEGASUS_CLWB_VERIFY=1`):
        // strictly skips write-only `bar_mapped` pointers so BAR memory is never CPU-read.
        if crate::perf_flags::opt_clwb_verify() && !self.bar_mapped {
            copied += self.verify_clwb_oracle(clwb, from, to);
        }
        copied
    }

    /// Dual-mode ReBAR write-only span copy without per-span `_mm_sfence()`.
    fn copy_bar_no_sfence(&self, from: usize, to: usize) -> usize {
        let (copy_lo, copy_hi) = self.ends();
        let (lo, hi) = (from.max(copy_lo), to.min(copy_hi));
        if lo >= hi {
            return 0;
        }
        let Some(base) = self.cpu_data_ptr() else {
            return 0;
        };
        let copy_piece = |a: usize, b: usize| -> usize {
            if a >= b {
                return 0;
            }
            let at = a - copy_lo;
            // SAFETY: `[at, at + (b - a))` lies inside the mapped BAR buffer.
            let into = unsafe { base.add(at) };
            let _ = crate::bar_memory::copy_title_to_bar_no_sfence(a as *const u8, into, b - a);
            b - a
        };
        if crate::regions::touches_taken(lo, hi - lo) {
            let taken = crate::regions::taken_ranges_meeting(lo, hi - lo);
            if !taken.is_empty() {
                return outside(lo, hi, taken)
                    .into_iter()
                    .map(|(a, b)| copy_piece(a, b))
                    .sum();
            }
        }
        copy_piece(lo, hi)
    }

    /// Diagnostics oracle (`PEGASUS_CLWB_VERIFY=1`) for non-BAR mirrored shadows:
    /// diffs `[from, to)` against title RAM; if any unannounced CPU byte differs,
    /// copies the missed bytes to self-heal immediately and demotes the shadow
    /// back to `crate::watch`.
    #[cold]
    fn verify_clwb_oracle(
        &self,
        clwb: &super::clwb::ClwbShadowState,
        from: usize,
        to: usize,
    ) -> usize {
        let (copy_lo, copy_hi) = self.ends();
        let (lo, hi) = (from.max(copy_lo), to.min(copy_hi));
        if lo >= hi {
            return 0;
        }
        let Some(base) = self.cpu_data_ptr() else {
            return 0;
        };
        const CHUNK: usize = 64 << 10;
        let mut scratch = vec![0u8; (hi - lo).min(CHUNK)];
        let mut pos = lo;
        let mut healed = 0usize;
        while pos < hi {
            let n = (hi - pos).min(scratch.len());
            let buf = &mut scratch[..n];
            if crate::host::read_title(pos as *const u8, buf) {
                let offset = pos - copy_lo;
                // SAFETY: `self.bar_mapped == false`, so `base` is system-RAM L0 `SHARED` mirror.
                let mirror = unsafe { std::slice::from_raw_parts(base.add(offset), n) };
                if mirror != buf {
                    clwb.note_verify_mismatch();
                    tracing::warn!(
                        shadow_id = self.id,
                        start = format_args!("{:#x}", self.start),
                        len = self.len,
                        mismatch_at = format_args!("{pos:#x}"),
                        chunk_bytes = n,
                        "clwb_verify: detected unannounced CPU write; self-healing and demoting shadow"
                    );
                    healed += self.copy(pos, pos + n);
                    clwb.demote_to_watch();
                }
            }
            pos += n;
        }
        healed
    }

    // A partial request with no previous whole-page stamp is always stale,
    // and cannot earn a stamp. Copy exactly those bytes without resetting
    // write-watch bits or arming new guards. Another mirror can still need
    // the kernel's dirty bits. Keep the same lock through the copy as take_stale.
    fn unstamped_partial(
        &self,
        lo: usize,
        hi: usize,
    ) -> Option<std::sync::MutexGuard<'_, Vec<u64>>> {
        if lo >= hi || lo / PAGE != (hi - 1) / PAGE || !crate::direct_native::watch_diet_active() {
            return None;
        }
        let (start, end) = self.ends();
        if lo < start
            || hi > end
            || !self.mirrored()
            || ((lo == start || lo.is_multiple_of(PAGE)) && (hi == end || hi.is_multiple_of(PAGE)))
        {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if crate::writers::watching_writers() {
            return None;
        }
        let book = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        (book.get(lo / PAGE - start / PAGE) == Some(&0)).then_some(book)
    }

    /// A hint only. Batching may widen the request, so refresh checks again.
    pub(crate) fn skip_partial_prefetch(&self, lo: usize, hi: usize) -> bool {
        self.unstamped_partial(lo, hi).is_some()
    }

    /// Refreshes `pieces` (ascending, apart, all inside `span`) with one
    /// ask of the watch over their whole extent. `None` when the copy is
    /// unwatched or the watch cannot answer (the copy is then marked
    /// unwatched): nothing was taken, and the caller decides how to go on.
    fn refresh_group(&self, pieces: &[(usize, usize)], span: (usize, usize)) -> Option<usize> {
        let (lo, hi) = (pieces[0].0, pieces[pieces.len() - 1].1);
        if !self.unwatched() {
            if pieces == [span]
                && let Some(_book) = self.unstamped_partial(lo, hi)
            {
                #[cfg(feature = "diagnostics")]
                self.why_stale(pieces, lo / PAGE, true);
                crate::watch::note_partial_copy();
                return Some(self.copy(lo, hi));
            }
            #[cfg(feature = "diagnostics")]
            let asked_at = std::time::Instant::now();
            let mut written = WATCH_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
            let result = if let Some(now) = crate::watch::writes_into(lo, hi, &mut written) {
                self.watched.store(WATCHED, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::watch::observe(lo, hi);
                    let micros = asked_at.elapsed().as_micros() as u64;
                    crate::regions::asked(lo, micros);
                    crate::askwhy::asked(lo, hi, micros);
                }
                let copied = self.take_stale(pieces, span, now, &written);
                #[cfg(feature = "diagnostics")]
                {
                    let asked: usize = pieces.iter().map(|p| p.1 - p.0).sum();
                    crate::copystat::add(crate::copystat::C::Checked, asked as u64);
                    crate::copystat::add(
                        crate::copystat::C::Unchanged,
                        asked.saturating_sub(copied) as u64,
                    );
                }
                Some(copied)
            } else {
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
                None
            };
            return_scratch(&WATCH_SCRATCH, written);
            return result;
        }
        None
    }

    /// Takes `[from, to)` whole: the watch has nothing to say about it.
    fn take_whole(&self, lo: usize, hi: usize) -> usize {
        let bytes = hi - lo;
        #[cfg(feature = "diagnostics")]
        let began = {
            crate::copystat::add(crate::copystat::C::WholeBytes, bytes as u64);
            crate::askwhy::whole(bytes);
            crate::regions::why(lo, hi, ReadReason::NotWatched);
            std::time::Instant::now()
        };
        self.copy(lo, hi);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(lo, bytes, began.elapsed().as_micros() as u64);
        bytes
    }

    /// One answer of the watch applied to `pieces` (ascending, apart): the
    /// pages they touch that the title wrote after the page book's stamp, or
    /// that were never taken whole, are stale. All pages are judged before
    /// any is stamped, so a page two pieces share is taken for both. A stale
    /// page is stamped `now` when `span` holds all of it that is in the copy.
    /// Then each maximal run of stale pages is taken, cut to every piece it
    /// meets: next to a piece shaders may be writing the copy. `written` is
    /// the watch's last write per page, ascending.
    pub(super) fn take_stale(
        &self,
        pieces: &[(usize, usize)],
        span: (usize, usize),
        now: u64,
        written: &[(usize, u64)],
    ) -> usize {
        let (copy_lo, copy_hi) = self.ends();
        let book_base = copy_lo / PAGE;
        let first_page = pieces[0].0 / PAGE;
        let last_page = (pieces[pieces.len() - 1].1 - 1) / PAGE;
        let mut book = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written
            .iter()
            .copied()
            .filter(|&(page, _)| page >= first_page)
            .peekable();
        let mut taken_bytes = 0;
        // The first page of the stale run being gathered, and the first
        // piece a run may still meet.
        let mut run_from: Option<usize> = None;
        let mut next_piece = 0;
        for page in first_page..=last_page + 1 {
            let stale = page <= last_page && {
                let stamp = writes
                    .next_if(|&(at, _)| at == page)
                    .map_or(0, |(_, when)| when);
                let taken = &mut book[page - book_base];
                let stale = *taken == 0 || stamp > *taken;
                if stale {
                    #[cfg(feature = "diagnostics")]
                    self.why_stale(pieces, page, *taken == 0);
                    let (page_lo, page_hi) =
                        ((page * PAGE).max(copy_lo), ((page + 1) * PAGE).min(copy_hi));
                    if page_lo >= span.0 && page_hi <= span.1 {
                        *taken = now;
                    }
                }
                stale
            };
            match (stale, run_from) {
                (true, None) => run_from = Some(page),
                (false, Some(from_page)) => {
                    run_from = None;
                    taken_bytes +=
                        self.take_run(pieces, &mut next_piece, from_page * PAGE, page * PAGE);
                }
                _ => {}
            }
        }
        taken_bytes
    }

    /// Takes title memory `[lo, hi)` (a run of stale pages) where it meets
    /// `pieces`, from piece `*next` on; leaves `*next` at the first piece a
    /// later run may still meet.
    fn take_run(&self, pieces: &[(usize, usize)], next: &mut usize, lo: usize, hi: usize) -> usize {
        while pieces.get(*next).is_some_and(|piece| piece.1 <= lo) {
            *next += 1;
        }
        let meeting = pieces[*next..].iter().take_while(|piece| piece.0 < hi);
        meeting.map(|&(a, b)| self.copy(a.max(lo), b.min(hi))).sum()
    }

    /// Diagnostics: a stale `page` is said for each piece it meets, as first
    /// taken or as written.
    #[cfg(feature = "diagnostics")]
    fn why_stale(&self, pieces: &[(usize, usize)], page: usize, never: bool) {
        let (page_lo, page_hi) = (page * PAGE, (page + 1) * PAGE);
        let reason = if never {
            ReadReason::First
        } else {
            ReadReason::OurWrite
        };
        for &(a, b) in pieces
            .iter()
            .filter(|piece| piece.0 < page_hi && piece.1 > page_lo)
        {
            let (lo, hi) = (a.max(page_lo), b.min(page_hi));
            crate::regions::why(lo, hi, reason);
            crate::askwhy::said(hi - lo);
        }
    }

    /// Copies title memory `[from, to)`, cut to the copy and excluding any
    /// GPU-owned taken sub-ranges, into the copy and notes it for the card side.
    /// Returns the bytes copied.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (copy_lo, copy_hi) = self.ends();
        let (lo, hi) = (from.max(copy_lo), to.min(copy_hi));
        if lo >= hi {
            return 0;
        }
        let Some(base) = self.cpu_data_ptr() else {
            return 0;
        };
        if crate::regions::touches_taken(lo, hi - lo) {
            let taken = crate::regions::taken_ranges_meeting(lo, hi - lo);
            if !taken.is_empty() {
                let mut total = 0;
                for (a, b) in outside(lo, hi, taken) {
                    total += self.copy_span(copy_lo, base, a, b);
                }
                return total;
            }
        }
        self.copy_span(copy_lo, base, lo, hi)
    }

    fn copy_span(&self, copy_lo: usize, base: *mut u8, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        crate::regions::read(lo, hi);
        let (at, end) = (lo - copy_lo, hi - copy_lo);
        // SAFETY: `at` lies within the copy's mapping.
        let into = unsafe { base.add(at) };
        crate::host::copy_mapped(into, lo as *const u8, hi - lo, false);
        self.card_changed(at, end);
        hi - lo
    }

    /// At submission: title memory a submission's lists read through views
    /// of the engine's size (`crate::rootsize`), `ranges` in any order. Each
    /// is taken whole, except where shaders not yet merged back may be
    /// writing (left as [`Shadow::update`] leaves them) and where final
    /// ranges the copy holds lie (`crate::finals`). Returns the ranges after
    /// joining, the bytes copied and the bytes left to shader writes.
    pub(crate) fn take_exact(&self, asked: &[(usize, usize)]) -> (usize, usize, usize) {
        match self.mirrored() {
            true => self.exact_takes(asked).unwrap_or_default(),
            false => Default::default(),
        }
    }

    /// [`Shadow::take_exact`] of a mirrored copy; `None` when nothing asked
    /// lies in it.
    fn exact_takes(&self, asked: &[(usize, usize)]) -> Option<(usize, usize, usize)> {
        let cut = joined(asked.iter().filter_map(|&(a, b)| self.clip(a, b)).collect());
        let (&(lo, _), &(_, hi)) = (cut.first()?, cut.last()?);
        let mut excluded = self.declared_over(lo, hi, true);
        if crate::regions::touches_taken(lo, hi - lo) {
            let taken = crate::regions::taken_ranges_meeting(lo, hi - lo);
            if !taken.is_empty() {
                excluded.extend(taken);
                excluded = joined(excluded);
            }
        }
        let (mut taken, mut left_alone) = (0, 0);
        for &(a, b) in &cut {
            let free = outside(a, b, excluded.clone());
            left_alone += (b - a) - free.iter().map(|f| f.1 - f.0).sum::<usize>();
            taken += free
                .into_iter()
                .map(|(x, y)| self.take_sized(x, y))
                .sum::<usize>();
        }
        Some((cut.len(), taken, left_alone))
    }

    /// Takes `[from, to)` for [`Shadow::take_exact`]: final parts once per
    /// generation, the rest whole.
    fn take_sized(&self, from: usize, to: usize) -> usize {
        let take_final = |lo: usize, hi: usize| {
            crate::regions::why(lo, hi, ReadReason::FinalRange);
            self.copy(lo, hi)
        };
        let finals = crate::finals::refresh_finals(
            &self.finals,
            from,
            to,
            crate::finals::RefreshPath::RootViewBySize,
            take_final,
        );
        let (plain, final_bytes) = finals.unwrap_or_else(|| (vec![(from, to)], 0));
        let plain_bytes: usize = plain
            .into_iter()
            .map(|(lo, hi)| {
                crate::regions::why(lo, hi, ReadReason::RootViewBySize);
                self.copy(lo, hi)
            })
            .sum();
        final_bytes + plain_bytes
    }

    /// Whether [`Shadow::update`] of `len` bytes at `address` would leave
    /// title bytes behind, and why: a declared range there holds a page the
    /// title wrote since the copy took it. Asked of the journal alone, as
    /// the submission's one ask left it (`crate::watch::asked`); where it
    /// cannot say, the answer is yes. A page never taken whole counts as
    /// written if the title ever wrote it. The reason: 0 the memory is not
    /// watched, 1 the submission's ask did not cover the range (guarded view
    /// memory the kernel does not watch), 2 the journal has a write there
    /// after the copy's stamp (whole pages: the title may have written other
    /// bytes of the page than the declared ones).
    pub(crate) fn stale_why(&self, at: usize, bytes: usize) -> Option<usize> {
        if !self.mirrored() {
            return None;
        }
        let (from, to) = self.clip(at, at + bytes)?;
        if crate::direct_native::watch_exempt(from, to) {
            crate::native_book::note_watch_bypassed();
            return None;
        }
        let declared = self.declared_over(from, to, true);
        if declared.is_empty() {
            return None;
        }
        if let Some(clwb) = self.clwb.as_ref().filter(|_| self.clwb_covered()) {
            return declared
                .into_iter()
                .any(|(lo, hi)| clwb.has_dirty_in(lo, hi))
                .then_some(WRITTEN);
        }
        if self.unwatched() {
            return Some(UNWATCHED);
        }
        let book_base = self.start as usize / PAGE;
        let book = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = WATCH_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        let reason = stale_why_over_declared(
            &declared,
            &book,
            book_base,
            &mut written,
            crate::watch::asked_into,
        );
        return_scratch(&WATCH_SCRATCH, written);
        reason
    }

    /// Where [`Shadow::stale_why`] says yes: puts into the copy the bytes the
    /// title changed in declared ranges, and no others, so what shaders
    /// write beside them survives (`crate::host::late`). Closed ranges are
    /// left out: a card copy of the flight lands on them anyway.
    ///
    /// For each page the title wrote since the copy took it, title memory is
    /// compared with the copy's reference from when the range went to the
    /// shaders. A copy in the card's memory compares with its CPU side and
    /// sends each changed run up before the next submission (`runs_left` of
    /// them at most); other copies compare with the snapshot and put each
    /// change into both copy and snapshot, so the compare after the card ran
    /// counts it as the title's, not the shaders'.
    ///
    /// Returns whether the caller must settle the flights instead: the
    /// memory is not watched, the watch cannot answer, a snapshot is missing
    /// or `runs_left` ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
    ) -> bool {
        // Memory the GPU owns never takes the title's bytes.
        if !self.mirrored() {
            return false;
        }
        let Some((from, to)) = self.clip(address, address + len) else {
            return false;
        };
        let declared = self.declared_over(from, to, false);
        if declared.is_empty() {
            return false;
        }
        if self.unwatched() {
            tally(&MERGE_SETTLES[0], 1);
            return true;
        }
        let (copy_lo, copy_hi) = self.ends();
        let book_base = copy_lo / PAGE;
        let mut scratch = vec![0u8; PAGE];
        for (lo, hi) in declared {
            // Asked as a refresh asks (journal, kernel, then guards): the
            // journal alone knew nothing of guarded view memory, which was
            // every case in one run, and settled the flights 4-5 times a
            // frame with no page to look at.
            let Some((now, written)) = crate::watch::writes(lo, hi) else {
                tally(&MERGE_SETTLES[1], 1);
                return true;
            };
            let newer_pages: Vec<usize> = {
                let book = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                written
                    .into_iter()
                    .filter(|&(page, stamp)| behind(&book, book_base, page, stamp))
                    .map(|w| w.0)
                    .collect()
            };
            for page in newer_pages {
                let (a, b) = ((page * PAGE).max(lo), ((page + 1) * PAGE).min(hi));
                if a >= b {
                    continue;
                }
                match self.merge_page(a, &mut scratch[..b - a], runs_left) {
                    PageMerge::NotThere => continue,
                    PageMerge::Settle => return true,
                    PageMerge::Done => {}
                }
                // Stamped when the range holds all of the page in the copy;
                // the rest of a page is the refresh's, which stamps whole
                // pages only, so the page is looked at again.
                if (page * PAGE).max(copy_lo) >= lo && ((page + 1) * PAGE).min(copy_hi) <= hi {
                    let mut book = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(taken) = book.get_mut(page - book_base) {
                        *taken = now;
                    }
                }
            }
        }
        false
    }

    /// Puts the title's changes of title memory `[at, at + title.len())`
    /// into the copy, for [`Shadow::merge_under_writes`]. The reference's
    /// lock is held from before title memory is read until its changes are
    /// in: the relay stores what the card wrote into title memory and the
    /// reference under the same lock, and a page read before such a merge
    /// and compared after it would take the card's bytes for the title's.
    fn merge_page(&self, at: usize, title: &mut [u8], runs_left: &mut usize) -> PageMerge {
        let mut reference = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if !crate::host::read_into(at as *const u8, title) {
            return PageMerge::NotThere;
        }
        tally(&MERGED[0], 1);
        let offset = at - self.start as usize;
        let count = |bytes: usize| {
            tally(&MERGED[1], 1);
            tally(&MERGED[2], bytes as u64);
        };
        if self.card.is_some() {
            let Some(base) = self.cpu_data_ptr() else {
                return PageMerge::Settle;
            };
            // SAFETY: inside the mapping of the CPU side, in the PC's memory,
            // which only the submitting thread writes.
            let side = unsafe { std::slice::from_raw_parts_mut(base.add(offset), title.len()) };
            let changes = changed_runs(title, side);
            if changes.len() > *runs_left {
                tally(&MERGE_SETTLES[3], 1);
                return PageMerge::Settle;
            }
            *runs_left -= changes.len();
            for (r, n) in changes {
                side[r..r + n].copy_from_slice(&title[r..r + n]);
                self.card_changed(offset + r, offset + r + n);
                count(n);
            }
            return PageMerge::Done;
        }
        let Some(snapshot) = reference.as_mut() else {
            tally(&MERGE_SETTLES[2], 1);
            return PageMerge::Settle;
        };
        // SAFETY: the snapshot has room for the whole copy and holds this
        // declared range's bytes at the copy's offsets (`writing`).
        let held = unsafe {
            std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(offset), title.len())
        };
        for (r, n) in changed_runs(title, held) {
            // SAFETY: inside the copy's mapping. The card may be writing
            // beside these bytes; only these are stored, never read.
            unsafe {
                self.data
                    .add(offset + r)
                    .copy_from_nonoverlapping(title.as_ptr().add(r), n)
            };
            held[r..r + n].copy_from_slice(&title[r..r + n]);
            count(n);
        }
        PageMerge::Done
    }
}

#[cfg(test)]
mod p43c_tests {
    use super::*;

    #[test]
    fn stale_why_clips_partial_gpu_owned_overlap_without_spurious_not_asked() {
        const BASE: usize = 0x0000_743C_D000_0000;
        const OWNED_LO: usize = BASE + PAGE;
        const END: usize = BASE + 3 * PAGE;
        const P0: usize = BASE / PAGE;

        // Mark middle page `[BASE + PAGE, BASE + 2*PAGE)` GPU-owned.
        assert!(crate::regions::take(OWNED_LO, PAGE));

        // Simulate `ask_watch`/`ask_once` journal containing ONLY the clipped writable
        // sub-spans (NOT the skipped GPU-owned middle page!).
        let mut prefetched = Vec::new();
        crate::direct_native::clip_watch_ask_span(BASE, END, false, &mut prefetched);
        assert_eq!(prefetched, vec![(BASE, OWNED_LO), (OWNED_LO + PAGE, END)]);

        let book = vec![10u64; 3]; // all 3 pages taken at stamp 10
        let mut scratch = Vec::new();

        // 1. Clean writable sub-spans covered by journal -> `None` (no spurious `NOT_ASKED`!).
        let clean =
            stale_why_over_declared(&[(BASE, END)], &book, P0, &mut scratch, |lo, hi, out| {
                out.clear();
                prefetched
                    .iter()
                    .any(|&(p_lo, p_hi)| p_lo <= lo && hi <= p_hi)
                    .then_some(10)
            });
        assert_eq!(clean, None);

        // 2. Dirty write on writable tail page (stamp 11 > 10) -> detected as `Some(WRITTEN)`.
        let dirty =
            stale_why_over_declared(&[(BASE, END)], &book, P0, &mut scratch, |lo, hi, out| {
                out.clear();
                if !prefetched
                    .iter()
                    .any(|&(p_lo, p_hi)| p_lo <= lo && hi <= p_hi)
                {
                    return None;
                }
                if lo <= OWNED_LO + PAGE && hi > OWNED_LO + PAGE {
                    out.push((P0 + 2, 11));
                }
                Some(11)
            });
        assert_eq!(dirty, Some(WRITTEN));

        // 3. Wholly GPU-owned declared span -> `None` without ever calling `asked_into`.
        let mut called = false;
        let fully_owned = stale_why_over_declared(
            &[(OWNED_LO, OWNED_LO + PAGE)],
            &book,
            P0,
            &mut scratch,
            |_, _, _| {
                called = true;
                None
            },
        );
        assert_eq!(fully_owned, None);
        assert!(!called);

        // 4. Writable sub-span missing from journal -> still reports `Some(NOT_ASKED)`.
        let missing =
            stale_why_over_declared(&[(BASE, END)], &book, P0, &mut scratch, |_, _, out| {
                out.clear();
                None
            });
        assert_eq!(missing, Some(NOT_ASKED));

        assert!(crate::regions::untake(OWNED_LO));
    }
}
