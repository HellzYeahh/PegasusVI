//! The root arguments a host list already holds, so a bind sends only what
//! changed.
//!
//! D3D12 keeps a list's root arguments from draw to draw for as long as the
//! root signature at that bind point stays. The driver under us
//! (vkd3d-proton) does not compare them: every set call marks its parameter
//! dirty and the next draw uploads whatever is dirty, equal or not. So the
//! comparison happens here, per bind point (graphics, compute) and root
//! parameter.
//!
//! Everything known is dropped when a root signature is set at the bind
//! point ([`HeldArgs::begin`]). Anything else that sets root arguments on the
//! list (a pass of the layer's own) sets its own root signature first, and
//! the next bind then sets the pipeline's again (`State::compute_state_taken`,
//! `State::forget_host_state`). A single dword written into a block of constants
//! by other means makes that parameter unknown ([`HeldArgs::forget`]).

/// A run of words within a block of root constants.
type WordRun = std::ops::Range<usize>;

use windows::Win32::Graphics::Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE;

use crate::host::HostList;
use crate::tablefill::{self as tally, Tally};

/// The address-valued kinds of root argument.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Arg {
    Srv,
    Cbv,
    Uav,
    Table,
}

/// Inline root-parameter slots kept directly on [`HeldArgs`] (zero heap indirection for
/// every root signature with `<= 16` parameters — covers >99% of RAGE graphics/compute roots).
const INLINE_PARAMS: usize = 16;
/// Inline root-constant dword arena per bind point. D3D12 hard-caps an entire root
/// signature at 64 dwords total, so every valid root signature's root constants fit
/// inside a single 256-byte (4-cache-line) inline arena with zero heap allocations.
const INLINE_ARENA_WORDS: usize = 64;
/// Sentinel offset in [`HeldArgs::const_meta`] indicating a parameter spilled to `overflow`.
const SPILL_OFFSET: u8 = u8::MAX;

impl Arg {
    #[inline]
    const fn tag(self) -> u8 {
        match self {
            Arg::Srv => 1,
            Arg::Cbv => 2,
            Arg::Uav => 3,
            Arg::Table => 4,
        }
    }
}

/// Cold overflow record used strictly when `index >= INLINE_PARAMS` or cumulative
/// root constants on one signature exceed [`INLINE_ARENA_WORDS`].
#[derive(Default)]
struct OverflowParam {
    index: u32,
    known: bool,
    /// `0` = constants in `words`; `1..=4` = `Arg::tag()` with address in `addr`.
    kind_tag: u8,
    addr: u64,
    words: Vec<u32>,
}

pub(super) struct HeldArgs {
    /// Bitmask of inline parameters (`0..16`) currently known at `[graphics, compute]`.
    /// Lets [`Self::begin`] reset all inline root arguments in ONE integer store.
    known_mask: [u16; 2],
    /// Bitmask of inline parameters (`0..16`) holding constants (when also known) or
    /// owning a reusable slice in `const_arena` since the last [`Self::begin`].
    const_mask: [u16; 2],
    /// Bump cursor (`0..=64`) into `const_arena[side]`, reset to `0` on [`Self::begin`].
    arena_used: [u8; 2],
    /// SoA inline root address/table cache: `(Arg::tag(), gpu_addr)` — 16 B/slot, 4 cache lines.
    addrs: [[(u8, u64); INLINE_PARAMS]; 2],
    /// `(offset, len)` inside `const_arena[side]` for each inline slot (`offset == SPILL_OFFSET` if spilled).
    const_meta: [[(u8, u8); INLINE_PARAMS]; 2],
    /// 256-byte per-bind-point inline root-constant arena covering D3D12's full 64-dword cap.
    const_arena: [[u32; INLINE_ARENA_WORDS]; 2],
    /// Cold spillover storage for `index >= 16` or >64 cumulative constant dwords.
    overflow: [Vec<OverflowParam>; 2],
}

impl Default for HeldArgs {
    fn default() -> Self {
        Self {
            known_mask: [0; 2],
            const_mask: [0; 2],
            arena_used: [0; 2],
            addrs: [[(0, 0); INLINE_PARAMS]; 2],
            const_meta: [[(SPILL_OFFSET, 0); INLINE_PARAMS]; 2],
            const_arena: [[0; INLINE_ARENA_WORDS]; 2],
            overflow: [Vec::new(), Vec::new()],
        }
    }
}

impl HeldArgs {
    /// A root signature was set at this bind point: nothing is known there.
    #[inline]
    pub(super) fn begin(&mut self, compute: bool) {
        let side = usize::from(compute);
        self.known_mask[side] = 0;
        self.const_mask[side] = 0;
        self.arena_used[side] = 0;
        if !self.overflow[side].is_empty() {
            for param in &mut self.overflow[side] {
                param.known = false;
            }
        }
    }

    /// Root parameter `index` was written to by other means.
    #[inline]
    pub(super) fn forget(&mut self, compute: bool, index: u32) {
        let side = usize::from(compute);
        let at = index as usize;
        if at < INLINE_PARAMS {
            self.known_mask[side] &= !(1u16 << at);
            if self.const_meta[side][at].0 == SPILL_OFFSET
                && let Some(p) = self.overflow[side].iter_mut().find(|p| p.index == index)
            {
                p.known = false;
            }
        } else if let Some(p) = self.overflow[side].iter_mut().find(|p| p.index == index) {
            p.known = false;
        }
    }

    #[cold]
    #[inline(never)]
    fn overflow_param_mut(&mut self, side: usize, index: u32) -> &mut OverflowParam {
        let list = &mut self.overflow[side];
        if let Some(pos) = list.iter().position(|p| p.index == index) {
            return &mut list[pos];
        }
        list.push(OverflowParam {
            index,
            known: false,
            kind_tag: 0,
            addr: 0,
            words: Vec::new(),
        });
        list.last_mut().expect("just pushed overflow param")
    }

    /// Checks and records an address/table argument without emitting D3D12 commands.
    /// Returns `true` when the list already held the exact same `(kind, value)`.
    #[inline]
    pub(super) fn keep_or_record_address(
        &mut self,
        compute: bool,
        index: u32,
        kind: Arg,
        value: u64,
    ) -> bool {
        let side = usize::from(compute);
        let tag = kind.tag();
        let at = index as usize;
        if at < INLINE_PARAMS {
            let bit = 1u16 << at;
            let known_addr =
                (self.known_mask[side] & bit) != 0 && (self.const_mask[side] & bit) == 0;
            if known_addr && self.addrs[side][at] == (tag, value) {
                return true;
            }
            self.addrs[side][at] = (tag, value);
            self.known_mask[side] |= bit;
            self.const_mask[side] &= !bit;
            if self.const_meta[side][at].0 == SPILL_OFFSET
                && let Some(p) = self.overflow[side].iter_mut().find(|p| p.index == index)
            {
                p.known = false;
            }
            return false;
        }
        let p = self.overflow_param_mut(side, index);
        if p.known && p.kind_tag == tag && p.addr == value {
            return true;
        }
        p.known = true;
        p.kind_tag = tag;
        p.addr = value;
        false
    }

    /// Puts a root view (`kind` a view kind, `value` its GPU address) or a
    /// descriptor table (`value` its handle) at root parameter `index`,
    /// unless the list holds exactly that there already.
    ///
    /// # Safety
    /// `list` is open with the root signature of `index` set at this bind
    /// point; the address stays valid until the list has run, the handle is
    /// in the bound heap.
    #[inline]
    pub(super) unsafe fn set(
        &mut self,
        list: &HostList,
        compute: bool,
        index: u32,
        kind: Arg,
        value: u64,
    ) {
        let is_table = kind == Arg::Table;
        if self.keep_or_record_address(compute, index, kind, value) {
            tally::add(
                if is_table {
                    Tally::TablesKept
                } else {
                    Tally::ViewsKept
                },
                1,
            );
            return;
        }
        tally::add(
            if is_table {
                Tally::TablesSent
            } else {
                Tally::ViewsSent
            },
            1,
        );
        let raw_kind = match kind {
            Arg::Srv => crate::pegasus_coalesce::ROOT_ARG_SRV,
            Arg::Cbv => crate::pegasus_coalesce::ROOT_ARG_CBV,
            Arg::Uav => crate::pegasus_coalesce::ROOT_ARG_UAV,
            Arg::Table => crate::pegasus_coalesce::ROOT_ARG_TABLE,
        };
        if list
            .coalesce
            .push_root_address(list, compute, raw_kind, index, value)
        {
            return;
        }
        let gl = list.d3d_list_direct();
        // SAFETY: as the caller promises.
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value };
        unsafe {
            if compute {
                match kind {
                    Arg::Srv => gl.SetComputeRootShaderResourceView(index, value),
                    Arg::Cbv => gl.SetComputeRootConstantBufferView(index, value),
                    Arg::Uav => gl.SetComputeRootUnorderedAccessView(index, value),
                    Arg::Table => gl.SetComputeRootDescriptorTable(index, table),
                }
            } else {
                match kind {
                    Arg::Srv => gl.SetGraphicsRootShaderResourceView(index, value),
                    Arg::Cbv => gl.SetGraphicsRootConstantBufferView(index, value),
                    Arg::Uav => gl.SetGraphicsRootUnorderedAccessView(index, value),
                    Arg::Table => gl.SetGraphicsRootDescriptorTable(index, table),
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn update_constants_overflow(&mut self, side: usize, index: u32, block: &[u32]) -> WordRun {
        let at = index as usize;
        let p = self.overflow_param_mut(side, index);
        let held = (p.known && p.kind_tag == 0).then_some(p.words.as_slice());
        let needed = constant_span(held, block);
        if needed.is_empty() {
            return needed;
        }
        p.known = true;
        p.kind_tag = 0;
        if p.words.len() == block.len() {
            p.words[needed.clone()].copy_from_slice(&block[needed.clone()]);
        } else {
            p.words.clear();
            p.words.extend_from_slice(block);
        }
        if at < INLINE_PARAMS {
            let bit = 1u16 << at;
            self.const_meta[side][at] = (SPILL_OFFSET, 0);
            self.const_mask[side] |= bit;
            self.known_mask[side] |= bit;
        }
        needed
    }

    /// Records `block` as the constants of root parameter `index` and
    /// returns the words the list still needs (empty: it holds them all).
    #[inline]
    pub(super) fn update_constants(&mut self, compute: bool, index: u32, block: &[u32]) -> WordRun {
        let side = usize::from(compute);
        let at = index as usize;
        let len = block.len();
        if at < INLINE_PARAMS && len <= INLINE_ARENA_WORDS {
            let bit = 1u16 << at;
            if (self.const_mask[side] & bit) != 0 {
                let (off, old_len) = self.const_meta[side][at];
                if off != SPILL_OFFSET && usize::from(old_len) == len {
                    let start = usize::from(off);
                    let dst = &mut self.const_arena[side][start..start + len];
                    if (self.known_mask[side] & bit) != 0 {
                        if dst == block {
                            return 0..0;
                        }
                        let needed = diff_same_len(dst, block);
                        dst[needed.clone()].copy_from_slice(&block[needed.clone()]);
                        return needed;
                    }
                    dst.copy_from_slice(block);
                    self.known_mask[side] |= bit;
                    return 0..len;
                }
            }
            let used = usize::from(self.arena_used[side]);
            if used + len <= INLINE_ARENA_WORDS {
                self.const_arena[side][used..used + len].copy_from_slice(block);
                self.const_meta[side][at] = (used as u8, len as u8);
                self.arena_used[side] = (used + len) as u8;
                self.const_mask[side] |= bit;
                self.known_mask[side] |= bit;
                return 0..len;
            }
        }
        self.update_constants_overflow(side, index, block)
    }

    /// Puts `block`, the whole of root parameter `index`, on the list,
    /// sending only the run of words that differs from what it holds.
    ///
    /// # Safety
    /// `list` is open with the root signature of `index` set at this bind
    /// point, and `block` is as long as the parameter.
    pub(super) unsafe fn constants(
        &mut self,
        list: &HostList,
        compute: bool,
        index: u32,
        block: &[u32],
    ) {
        let needed = self.update_constants(compute, index, block);
        if needed.is_empty() {
            tally::add(Tally::ConstantsKept, 1);
            return;
        }
        tally::add(Tally::ConstantsSent, 1);
        let first = needed.start as u32;
        let run = &block[needed];
        if list
            .coalesce
            .push_root_constants(list, compute, index, first, run)
        {
            return;
        }
        let gl = list.d3d_list_direct();
        // SAFETY: as the caller promises. The words outside `run` are
        // already on the list under this signature and bind point, and D3D12
        // keeps root constants that are not written.
        unsafe {
            if compute {
                gl.SetComputeRoot32BitConstants(
                    index,
                    run.len() as u32,
                    run.as_ptr().cast(),
                    first,
                );
            } else {
                gl.SetGraphicsRoot32BitConstants(
                    index,
                    run.len() as u32,
                    run.as_ptr().cast(),
                    first,
                );
            }
        }
    }
}

/// Computes `first..last + 1` of differing words between two equal-length non-equal slices.
#[inline]
fn diff_same_len(held: &[u32], wanted: &[u32]) -> WordRun {
    let n = wanted.len();
    let mut first = 0usize;
    while first < n && held[first] == wanted[first] {
        first += 1;
    }
    if first == n {
        return WordRun::default();
    }
    let mut last = n - 1;
    while last > first && held[last] == wanted[last] {
        last -= 1;
    }
    first..last + 1
}

/// The words of `wanted` a list holding `held` must be sent: one run from
/// the first word that differs to the last, so one call covers every change
/// even with equal words between. Everything when `held` is unknown or of
/// another length; nothing when the two are equal.
#[inline]
pub(super) fn constant_span(held: Option<&[u32]>, wanted: &[u32]) -> WordRun {
    let n = wanted.len();
    let Some(held) = held.filter(|h| h.len() == n) else {
        return 0..n;
    };
    if held == wanted {
        return WordRun::default();
    }
    diff_same_len(held, wanted)
}

impl super::State {
    /// Sets the root signature `root` at the bind point through `put`
    /// unless the list has it there; a new one leaves no argument known.
    pub(super) fn bind_root_if_changed(&mut self, compute: bool, root: usize, put: impl FnOnce()) {
        let point = usize::from(compute);
        if self.host_roots[point] == root {
            return;
        }
        put();
        self.host_roots[point] = root;
        self.on_list.begin(compute);
    }
}

#[cfg(test)]
mod tests {
    use super::constant_span;
    use crate::draw::State;

    #[test]
    fn signature_changes_and_list_resets_drop_what_is_known() {
        let mut list_state = Box::<State>::default();
        let (one, two) = ([1, 2, 3, 4], [1, 9, 3, 4]);
        // Only the D3D12 call is stood in for; the cache, its invalidation and
        // the span are the real ones, on both bind points.
        list_state.bind_root_if_changed(false, 1, || {});
        list_state.bind_root_if_changed(true, 1, || {});
        let sent = |st: &mut State, compute, index, block: &[u32]| {
            st.on_list.update_constants(compute, index, block)
        };
        assert_eq!(sent(&mut list_state, false, 0, &one), 0..4);
        assert_eq!(sent(&mut list_state, false, 1, &one), 0..4);
        assert_eq!(sent(&mut list_state, true, 0, &one), 0..4);
        list_state.bind_root_if_changed(false, 1, || panic!("the same signature was set again"));
        assert_eq!(sent(&mut list_state, false, 0, &two), 1..2);
        assert_eq!(sent(&mut list_state, false, 0, &two), 0..0);

        // A word written by other means drops only its parameter.
        list_state.on_list.forget(false, 0);
        assert_eq!(sent(&mut list_state, false, 0, &two), 0..4);
        assert_eq!(sent(&mut list_state, false, 1, &one), 0..0);

        // A new graphics signature leaves compute alone.
        list_state.bind_root_if_changed(false, 2, || {});
        assert_eq!(sent(&mut list_state, false, 0, &one), 0..4);
        assert_eq!(sent(&mut list_state, false, 1, &one), 0..4);
        assert_eq!(sent(&mut list_state, true, 0, &two), 1..2);
        list_state.compute_state_taken();
        list_state.bind_root_if_changed(true, 1, || {});
        assert_eq!(sent(&mut list_state, true, 0, &two), 0..4);
        assert_eq!(sent(&mut list_state, false, 0, &one), 0..0);

        // The list is reset and used again with the same signatures and words.
        list_state.reset(std::ptr::null());
        list_state.bind_root_if_changed(false, 2, || {});
        list_state.bind_root_if_changed(true, 1, || {});
        assert_eq!(sent(&mut list_state, false, 0, &one), 0..4);
        assert_eq!(sent(&mut list_state, true, 0, &two), 0..4);
    }

    #[test]
    fn spans_cover_the_first_to_the_last_change() {
        let one = [1, 2, 3, 4, 5, 6];
        let two = [1, 7, 3, 8, 5, 6];
        assert_eq!(constant_span(None, &one), 0..6);
        assert_eq!(constant_span(Some(&one[..3]), &one), 0..6);
        assert_eq!(constant_span(Some(&one), &one), 0..0);
        assert_eq!(constant_span(Some(&one), &two), 1..4);
        assert_eq!(constant_span(Some(&[0]), &[1]), 0..1);
        assert_eq!(constant_span(Some(&[]), &[]), 0..0);
        assert_eq!(constant_span(None, &[]), 0..0);
    }

    #[test]
    fn writing_each_span_rebuilds_every_block() {
        let mut lcg = 23u64;
        for block_len in 1..=64 {
            let mut held = vec![0; block_len];
            for round in 0..500 {
                let mut wanted = held.clone();
                for _ in 0..round % 9 {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    wanted[(lcg >> 32) as usize % block_len] = lcg as u32;
                }
                let unknown = round % 13 == 0;
                let span = constant_span((!unknown).then_some(held.as_slice()), &wanted);
                if unknown {
                    assert_eq!(span, 0..block_len);
                }
                held[span.clone()].copy_from_slice(&wanted[span]);
                assert_eq!(held, wanted);
            }
        }
    }

    #[test]
    fn arena_reuse_and_overflow_spill_preserve_exact_semantics() {
        use super::{Arg, HeldArgs};
        let mut h = HeldArgs::default();
        let w16 = [7u32; 16];
        let mut w16_mod = w16;
        w16_mod[11] = 99;
        // Fill 4×16 = 64 dwords inside inline arena (zero spill).
        for slot in 0..4u32 {
            assert_eq!(h.update_constants(false, slot, &w16), 0..16);
            assert_eq!(h.update_constants(false, slot, &w16), 0..0);
        }
        assert!(h.overflow[0].is_empty(), "64 dwords fit in inline arena");
        // Forget slot 1 and rewrite same length: reuses arena slice in-place without spilling.
        h.forget(false, 1);
        assert_eq!(h.update_constants(false, 1, &w16_mod), 0..16);
        assert!(h.overflow[0].is_empty(), "forget+rewrite reuses arena slot");
        assert_eq!(h.update_constants(false, 1, &w16), 11..12);
        // 5th 16-dword slot (>64 cumulative dwords) spills cleanly to overflow.
        assert_eq!(h.update_constants(false, 4, &w16), 0..16);
        assert_eq!(h.update_constants(false, 4, &w16), 0..0);
        assert_eq!(h.update_constants(false, 4, &w16_mod), 11..12);
        h.forget(false, 4);
        assert_eq!(h.update_constants(false, 4, &w16_mod), 0..16);
        // High parameter index >= 16 spills cleanly for both addresses and constants.
        assert!(!h.keep_or_record_address(false, 18, Arg::Table, 0x1000));
        assert!(h.keep_or_record_address(false, 18, Arg::Table, 0x1000));
        assert!(!h.keep_or_record_address(false, 18, Arg::Cbv, 0x1000));
        assert_eq!(h.update_constants(false, 19, &w16), 0..16);
        assert_eq!(h.update_constants(false, 19, &w16), 0..0);
        // begin() invalidates both inline and overflow parameters.
        h.begin(false);
        assert!(!h.keep_or_record_address(false, 18, Arg::Cbv, 0x1000));
        assert_eq!(h.update_constants(false, 4, &w16_mod), 0..16);
    }

    #[test]
    fn microbench_inline_held_args_vs_heap_vec_baseline() {
        use super::{Arg, HeldArgs};

        // Exact pre-B2 Vec<Param> baseline layout.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LegacyHolds {
            Address(Arg, u64),
            Constants,
        }
        #[derive(Default)]
        struct LegacyParam {
            holds: Option<LegacyHolds>,
            words: Vec<u32>,
        }
        #[derive(Default)]
        struct LegacyHeld {
            params: [Vec<LegacyParam>; 2],
        }
        impl LegacyHeld {
            fn begin(&mut self, compute: bool) {
                for p in &mut self.params[usize::from(compute)] {
                    p.holds = None;
                }
            }
            fn param(&mut self, compute: bool, index: u32) -> &mut LegacyParam {
                let point = &mut self.params[usize::from(compute)];
                let at = index as usize;
                if at >= point.len() {
                    point.resize_with(at + 1, LegacyParam::default);
                }
                &mut point[at]
            }
            fn keep_or_record_addr(
                &mut self,
                compute: bool,
                index: u32,
                kind: Arg,
                v: u64,
            ) -> bool {
                let wanted = Some(LegacyHolds::Address(kind, v));
                let p = self.param(compute, index);
                if p.holds == wanted {
                    return true;
                }
                p.holds = wanted;
                false
            }
            fn update_constants(
                &mut self,
                compute: bool,
                index: u32,
                block: &[u32],
            ) -> std::ops::Range<usize> {
                let p = self.param(compute, index);
                let held = (p.holds == Some(LegacyHolds::Constants)).then_some(p.words.as_slice());
                let needed = constant_span(held, block);
                if needed.is_empty() {
                    return needed;
                }
                p.holds = Some(LegacyHolds::Constants);
                if p.words.len() == block.len() {
                    p.words[needed.clone()].copy_from_slice(&block[needed.clone()]);
                } else {
                    p.words.clear();
                    p.words.extend_from_slice(block);
                }
                needed
            }
        }

        const DRAWS: usize = 100_000;
        let block_a: [u32; 16] = std::array::from_fn(|i| (i as u32).wrapping_mul(0x9E37_79B9));
        let mut block_b = block_a;
        block_b[7] ^= 1;

        let mut legacy = LegacyHeld::default();
        let t0 = std::time::Instant::now();
        let mut acc_legacy = 0usize;
        for i in 0..DRAWS {
            if i & 7 == 0 {
                legacy.begin(false);
            }
            // Typical RAGE draw: 6 root tables/CBVs/SRVs + 1 b0 16-dword root constant block.
            for slot in 1..7u32 {
                let addr = 0x1000_0000u64 + ((slot as u64) << 12) + ((i & 1) as u64 * 64);
                let kept =
                    legacy.keep_or_record_addr(false, slot, Arg::Table, std::hint::black_box(addr));
                acc_legacy = acc_legacy.wrapping_add(usize::from(kept));
            }
            let src = if i & 3 == 0 { &block_b } else { &block_a };
            let span = legacy.update_constants(false, 0, std::hint::black_box(src));
            acc_legacy = acc_legacy.wrapping_add(span.len());
        }
        let legacy_ns = t0.elapsed().as_nanos() as f64 / DRAWS as f64;

        let mut fast = HeldArgs::default();
        let t1 = std::time::Instant::now();
        let mut acc_fast = 0usize;
        for i in 0..DRAWS {
            if i & 7 == 0 {
                fast.begin(false);
            }
            for slot in 1..7u32 {
                let addr = 0x1000_0000u64 + ((slot as u64) << 12) + ((i & 1) as u64 * 64);
                let kept = fast.keep_or_record_address(
                    false,
                    slot,
                    Arg::Table,
                    std::hint::black_box(addr),
                );
                acc_fast = acc_fast.wrapping_add(usize::from(kept));
            }
            let src = if i & 3 == 0 { &block_b } else { &block_a };
            let span = fast.update_constants(false, 0, std::hint::black_box(src));
            acc_fast = acc_fast.wrapping_add(span.len());
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / DRAWS as f64;

        assert_eq!(acc_legacy, acc_fast);
        eprintln!(
            "MICROBENCH HeldArgs(draw: 6 root args + 16dw b0 + begin/8): legacy_vec={legacy_ns:.1} ns/draw vs inline_soa_v2={fast_ns:.1} ns/draw ({:.2}x faster)",
            legacy_ns / fast_ns.max(0.1)
        );
    }
}
