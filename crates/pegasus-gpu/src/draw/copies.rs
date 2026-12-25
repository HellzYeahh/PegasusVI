//! Where a list's draws find the host copies of title memory: the memo of
//! answers `crate::shadow::find` gave this list, the blocks of upload memory
//! the list handed to the title itself, and (diagnostics builds) the checks
//! that a kept answer is still the one a fresh find would give.

use std::sync::Arc;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

#[cfg(feature = "diagnostics")]
use crate::descriptor::host::drawstat as stats;
use crate::host::HostList;
use crate::shadow::Shadow;

use super::State;

/// Who asks for a host copy by address. The order is the order of the
/// per-asker find counts (`stats::FINDS` plus the discriminant), which
/// the last one, counted on its own, stays out of.
#[derive(Clone, Copy)]
pub(super) enum Seeker {
    Vertex,
    IndexBuffer,
    RootConstantView,
    RootBias,
    Constants,
    Indirect,
    /// A table's buffer view, resolved by `buffer_copy` in one or two finds.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableBuffer,
    /// Counted under `stats::FIND_ROOT_SRV`.
    RootShaderView,
}

impl Seeker {
    /// What it asks for, in the words of the diagnostics.
    #[cfg(feature = "diagnostics")]
    pub(super) fn words(self) -> &'static str {
        match self {
            Self::Vertex => "a vertex buffer",
            Self::IndexBuffer => "an index buffer",
            Self::RootConstantView => "a root constant view",
            Self::RootBias => "a root view's bias",
            Self::Constants => "a table's constant view",
            Self::Indirect => "indirect arguments or count",
            Self::TableBuffer => "a table's buffer view",
            Self::RootShaderView => "a root shader resource view",
        }
    }

    /// The find count it adds to when the memo has no answer.
    #[cfg(feature = "diagnostics")]
    fn find_count(self) -> usize {
        match self {
            Self::RootShaderView => stats::FIND_ROOT_SRV,
            other => stats::FINDS + other as usize,
        }
    }
}

/// Who kept an answer, in the words of the checks.
#[cfg(feature = "diagnostics")]
const KEPT_BY_FEED: &str = "the fed heap";
#[cfg(feature = "diagnostics")]
const KEPT_BY_MEMO: &str = "the draw state's memo";

/// How many answers a [`FindAnswers`] holds.
const MEMO_ANSWERS: usize = 64;

/// The slot of a [`FindAnswers`] that answers for `address` and `len`: a
/// multiplicative hash of both, its top six bits.
pub(super) fn memo_slot(address: u64, len: u64) -> usize {
    let mixed = address ^ (address >> 17) ^ len.rotate_left(29);
    (mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize % MEMO_ANSWERS
}

/// One answer a memo keeps.
pub(super) struct Answer {
    address: u64,
    len: u64,
    copy: Arc<Shadow>,
}

/// The answers `crate::shadow::find` gave one list's draws, one per slot
/// ([`memo_slot`]; a later answer takes the slot over). The fed heap's
/// bytes are answered before the memo is looked at.
///
/// An answer holds while no change is told (`crate::descriptor::stage::changes_told`
/// counts every change of what `find` answers for an address, as
/// `crate::shadow` tells them) and within the frame it was given in: the
/// memo empties itself at the first ask after either moves. The list also
/// empties it when its tables are done and when its state is cleared, so it
/// keeps no copy longer than the list's own refreshes do and never stops
/// `crate::shadow::let_go_idle` from letting a window outside buffers go
/// after its list has run.
#[derive(Default)]
pub(super) struct FindAnswers {
    /// Sized at the first ask.
    pub(super) slots: Vec<Option<Answer>>,
    /// Bitmask of currently occupied slots in `0..MEMO_ANSWERS` (`64` bits), letting
    /// [`Self::empty`] clear ONLY populated slots via `TZCNT` + `BLSR` instead of wiping 64.
    occupied_mask: u64,
    /// How many slots hold an answer.
    pub(super) taken: usize,
    /// The change count and the frame the answers belong to.
    given_at: (u64, u64),
}

impl FindAnswers {
    #[inline]
    pub(super) fn empty(&mut self) {
        let mut mask = self.occupied_mask;
        if mask == 0 {
            return;
        }
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.slots[idx] = None;
        }
        self.occupied_mask = 0;
        self.taken = 0;
    }

    /// The host copy holding `len` bytes at `address`, borrowed from the fed
    /// heap or from this list's memo: no reference count moves on a hit,
    /// which keeps the eight recording threads from trading the counts'
    /// cache lines.
    #[track_caller]
    pub(super) fn find_ref(&mut self, address: u64, len: u64, who: Seeker) -> Option<&Arc<Shadow>> {
        #[cfg(not(feature = "diagnostics"))]
        let _ = who;
        if let Some(fed_copy) = crate::heapfeed::copy_holding(address, len) {
            #[cfg(feature = "diagnostics")]
            {
                stats::add(stats::RESOLVED_FED, 1);
                let asked_at = crate::descriptor::stage::changes_told();
                check_kept(who, KEPT_BY_FEED, (address, len), asked_at, fed_copy);
            }
            return Some(fed_copy);
        }
        let current = (
            crate::descriptor::stage::changes_told(),
            crate::frame::frame_index(),
        );
        if current != self.given_at {
            self.empty();
            self.given_at = current;
        }
        if self.slots.len() != MEMO_ANSWERS {
            self.slots.resize_with(MEMO_ANSWERS, Default::default);
        }
        let slot = memo_slot(address, len);
        let known = matches!(&self.slots[slot], Some(answer) if answer.address == address && answer.len == len);
        if !known {
            #[cfg(feature = "diagnostics")]
            stats::add(who.find_count(), 1);
            let copy = crate::shadow::find(address, len)?;
            let held = self.slots[slot].replace(Answer { address, len, copy });
            self.occupied_mask |= 1u64 << slot;
            self.taken += usize::from(held.is_none());
            return self.slots[slot].as_ref().map(|answer| &answer.copy);
        }
        let answer = &self.slots[slot].as_ref()?.copy;
        #[cfg(feature = "diagnostics")]
        {
            stats::add(stats::RESOLVED_MEMO, 1);
            check_kept(who, KEPT_BY_MEMO, (address, len), self.given_at.0, answer);
        }
        answer.reused_answer();
        Some(answer)
    }

    /// [`FindAnswers::find_ref`], with a counted reference of its own.
    pub(super) fn find(&mut self, address: u64, len: u64, asker: Seeker) -> Option<Arc<Shadow>> {
        self.find_ref(address, len, asker).map(Arc::clone)
    }
}

/// Diagnostics: `kept`, the copy `keeper` holds for `who`'s `span` since
/// change count `asked_at`, set against what a find gives now.
#[cfg(feature = "diagnostics")]
#[track_caller]
fn check_kept(who: Seeker, keeper: &str, span: (u64, u64), asked_at: u64, kept: &Arc<Shadow>) {
    let (address, len) = span;
    let now_found = crate::shadow::find(address, len);
    let fresh = now_found.as_ref().map(|copy| (copy, address, len));
    kept_check::compare(
        who.words(),
        keeper,
        address,
        len,
        asked_at,
        None,
        Some((kept, address, len)),
        fresh,
    );
}

/// Diagnostics: a kept answer, whenever it is used, set against the one a
/// find gives now. Differences are counted and the first sixteen said.
#[cfg(feature = "diagnostics")]
pub(super) mod kept_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::descriptor::host::drawstat as stats;
    use crate::shadow::Shadow;

    /// A host copy as an answer holds it: the copy, the address read and
    /// the bytes read.
    type Held<'a> = Option<(&'a Arc<Shadow>, u64, u64)>;

    fn same(kept: Held, fresh: Held) -> bool {
        match (kept, fresh) {
            (Some((was, at, len)), Some((is, now_at, now_len))) => {
                Arc::ptr_eq(was, is) && (at, len) == (now_at, now_len)
            }
            (was, is) => was.is_none() && is.is_none(),
        }
    }

    fn told(held: Held) -> String {
        let Some((copy, at, len)) = held else {
            return String::from("none");
        };
        let (start, bytes) = copy.span();
        let (id, placement) = (copy.id(), copy.placement());
        format!("copy {id} of {start:#x}+{bytes:#x} ({placement}), read {at:#x}+{len:#x}")
    }

    /// `cache` kept `kept` for `asker` at change count `stamp`; a find now
    /// gives `fresh`. `range`: none for a memo, which any change empties;
    /// for a staged view, the range whose changes since `stamp` count.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::draw) fn compare(
        who: &str,
        keeper: &str,
        address: u64,
        len: u64,
        asked_at: u64,
        watched: Option<(u64, u64)>,
        kept: Held,
        fresh: Held,
    ) {
        stats::add(stats::CHECK_COMPARED, 1);
        if same(kept, fresh) {
            return;
        }
        // Whether a change was told since the stamp that may explain it (a
        // change on another thread replacing the answer meanwhile). If not,
        // a change of the answer went untold, which the kept answers rely
        // on never happening.
        let current = crate::descriptor::stage::changes_told();
        let explained = match watched {
            None => current != asked_at,
            Some(span) => crate::descriptor::stage::met_since(asked_at, span),
        };
        let counter = match explained {
            true => stats::CHECK_DIFFERENT_TOLD,
            false => stats::CHECK_DIFFERENT,
        };
        stats::add(counter, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) >= 16 {
            return;
        }
        tracing::warn!(
            address = format_args!("{address:#x}"),
            len,
            stamp = asked_at,
            now = current,
            told = explained,
            "bind path check: {keeper} kept for {who} another host copy than a find gives now: kept {}, \
             found {} (the first 16 are said)",
            told(kept),
            told(fresh),
        );
    }
}

/// Diagnostics: a push skipped as a repeat of `push` (at `address`, under
/// the note `under`) turned out missing from its list. Counted; the first
/// sixteen are said.
#[cfg(feature = "diagnostics")]
pub(super) fn repeat_differs(push: &str, address: u64, under: u64) {
    stats::add(stats::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    tracing::warn!(
        address = format_args!("{address:#x}"),
        note = under,
        "bind path check: {push} was skipped as a repeat but its list does not have it (the first 16 are said)"
    );
}

/// Memory the list handed the title to write on the CPU and read on the GPU
/// at the same address, until the list is reset. It is ours, from our
/// heap, not title memory: a root view inside it shows the block's bytes as
/// they stand when the list is submitted, from the host list's upload
/// memory, and no copy of title memory is made for it.
pub(super) struct UploadBlock {
    pub(super) start: u64,
    pub(super) len: u64,
    /// Where the block's bytes go in the host list's upload memory: the
    /// buffer, the offset in it and the host GPU address. Made at the first
    /// bind, and again after a cut (the part before keeps its own).
    pub(super) copy: Option<(ID3D12Resource, u64, u64)>,
}

impl UploadBlock {
    pub(super) fn holds(&self, address: u64) -> bool {
        address
            .checked_sub(self.start)
            .is_some_and(|into| into < self.len)
    }

    /// The block's place in `list`'s upload memory, taken and set to be
    /// filled at submission the first time it is asked for.
    fn placed(&mut self, list: &HostList) -> Option<&(ID3D12Resource, u64, u64)> {
        if self.copy.is_none() {
            let (buffer, offset, gpu, cpu) = list.scratch_view(self.len)?;
            let from = self.start as *const u8;
            list.defer_fill(
                cpu,
                from,
                self.len as usize,
                crate::host::StepSource::UploadFill,
            );
            self.copy = Some((buffer.to_owned(), offset, gpu));
        }
        self.copy.as_ref()
    }
}

impl State {
    /// The list handed `bytes` bytes at `start` to the title (`list.rs`,
    /// `allocate_upload`). Empty blocks are not kept.
    pub(crate) fn upload_block(&mut self, start: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.handed_uploads.push(UploadBlock {
            start,
            len: bytes,
            copy: None,
        });
    }

    /// `address` lies in a block the list handed out.
    pub(super) fn in_upload_block(&self, address: u64) -> bool {
        self.handed_uploads.iter().any(|block| block.holds(address))
    }

    /// A root view at `address`, inside a block the list handed out, as the
    /// host sees it: the buffer of `list`'s upload memory holding the
    /// block, the offset of `address` there, its host GPU address and the
    /// bytes left in the block from there. The bytes are filled at
    /// submission, once per block and host list.
    pub(super) fn upload_view(
        &mut self,
        list: &HostList,
        address: u64,
    ) -> Option<(ID3D12Resource, u64, u64, u64)> {
        let block = self
            .handed_uploads
            .iter_mut()
            .find(|block| block.holds(address))?;
        let offset_in = address - block.start;
        let rest = block.len - offset_in;
        let (buffer, offset, gpu) = block.placed(list)?;
        #[cfg(feature = "diagnostics")]
        super::counts::upload_view_shown(rest);
        Some((buffer.clone(), offset + offset_in, gpu + offset_in, rest))
    }
}
