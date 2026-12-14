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

/// What one root parameter of the list holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Holds {
    /// A view at this GPU address, or a table at this descriptor handle.
    Address(Arg, u64),
    /// The words in [`Param::words`].
    Constants,
}

#[derive(Default)]
struct Param {
    /// None: not known (nothing sent under this signature yet).
    holds: Option<Holds>,
    /// The constants last sent here. Their room is kept while the parameter
    /// is unknown or holds something else, so a later block of the same
    /// size is written in place.
    words: Vec<u32>,
}

#[derive(Default)]
pub(super) struct HeldArgs {
    /// Graphics, compute; by root parameter.
    params: [Vec<Param>; 2],
}

impl HeldArgs {
    /// A root signature was set at this bind point: nothing is known there.
    pub(super) fn begin(&mut self, compute: bool) {
        for param in &mut self.params[usize::from(compute)] {
            param.holds = None;
        }
    }

    /// Root parameter `index` was written to by other means.
    pub(super) fn forget(&mut self, compute: bool, index: u32) {
        if let Some(param) = self.params[usize::from(compute)].get_mut(index as usize) {
            param.holds = None;
        }
    }

    fn param(&mut self, compute: bool, index: u32) -> &mut Param {
        let point = &mut self.params[usize::from(compute)];
        let at = index as usize;
        if at >= point.len() {
            point.resize_with(at + 1, Param::default);
        }
        &mut point[at]
    }

    /// Puts a root view (`kind` a view kind, `value` its GPU address) or a
    /// descriptor table (`value` its handle) at root parameter `index`,
    /// unless the list holds exactly that there already.
    ///
    /// # Safety
    /// `list` is open with the root signature of `index` set at this bind
    /// point; the address stays valid until the list has run, the handle is
    /// in the bound heap.
    pub(super) unsafe fn set(
        &mut self,
        list: &HostList,
        compute: bool,
        index: u32,
        kind: Arg,
        value: u64,
    ) {
        let is_table = kind == Arg::Table;
        let wanted = Some(Holds::Address(kind, value));
        let param = self.param(compute, index);
        if param.holds == wanted {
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
        param.holds = wanted;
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
        let gl = list.d3d_list();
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

    /// Records `block` as the constants of root parameter `index` and
    /// returns the words the list still needs (empty: it holds them all).
    pub(super) fn update_constants(&mut self, compute: bool, index: u32, block: &[u32]) -> WordRun {
        let param = self.param(compute, index);
        let held = (param.holds == Some(Holds::Constants)).then_some(param.words.as_slice());
        let needed = constant_span(held, block);
        if needed.is_empty() {
            return needed;
        }
        param.holds = Some(Holds::Constants);
        if param.words.len() == block.len() {
            param.words[needed.clone()].copy_from_slice(&block[needed.clone()]);
        } else {
            param.words.clear();
            param.words.extend_from_slice(block);
        }
        needed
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
        let gl = list.d3d_list();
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

/// The words of `wanted` a list holding `held` must be sent: one run from
/// the first word that differs to the last, so one call covers every change
/// even with equal words between. Everything when `held` is unknown or of
/// another length; nothing when the two are equal.
pub(super) fn constant_span(held: Option<&[u32]>, wanted: &[u32]) -> WordRun {
    let Some(held) = held.filter(|h| h.len() == wanted.len()) else {
        return 0..wanted.len();
    };
    let differs = |at: &usize| held[*at] != wanted[*at];
    let Some(first) = (0..wanted.len()).find(differs) else {
        return WordRun::default();
    };
    let last = (first..wanted.len()).rev().find(differs).unwrap_or(first);
    first..last + 1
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
}
