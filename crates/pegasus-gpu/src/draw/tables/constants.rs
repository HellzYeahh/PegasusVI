//! Where a table's constant view, or a record carrying fed-heap bytes, is
//! read from by the translated shader (which loads constants raw through
//! `pegasus_shader::emit::SLOT_TABLES`).

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::askwhy::{self, Ask};
use crate::descriptor::host::HostHeap;
use crate::draw::{FindAnswers, Seeker};
use crate::host::{CARD_CONSTANTS as TALLY, HostList};
use crate::shadow::Shadow;

/// How many entries of a table starting at handle `table` (inside `heap`)
/// lie in the heap. Entry k sits at `table + 32k`, so it is inside exactly
/// while it is below the heap's end; worked out once per table so no entry
/// needs a division. Entries past this have no record.
pub(in crate::draw) fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    let bytes = heap.past_end().saturating_sub(table);
    u32::try_from(bytes.div_ceil(32)).unwrap_or(u32::MAX)
}

/// Where a draw reads a constant view's bytes.
pub(super) enum ConstSource {
    /// In the heap view (`HostHeap::heap_view`), this many 16-byte units in:
    /// the card reads the fed heap's bytes in place.
    HeapView(u32),
    /// At this byte of one of the host's buffers, 256-aligned with room for
    /// the view; the list makes a raw view of it at a slot of its own.
    Buffer(ID3D12Resource, u64),
}

/// For a constant view of `size` bytes at `address` that lies inside a
/// piece (`crate::pieces`) off a 256-byte boundary of its buffer: the
/// piece's system copy is final while the piece lives, so unless a program
/// was declared to write it, its bytes are read into the list's scratch
/// memory now and the view reads them there. None when a program writes
/// the piece or there is no scratch memory; the card copy is used then.
fn from_piece(list: &HostList, address: u64, size: u32) -> Option<ConstSource> {
    let bytes_n = u64::from(size);
    let Some(source) =
        crate::pieces::readable_unwritten(address, bytes_n, crate::pieces::PieceReader::Constants)
    else {
        TALLY[10].fetch_add(1, Relaxed);
        return None;
    };
    let Some((buffer, offset, _, dest)) = list.scratch_view(bytes_n) else {
        TALLY[11].fetch_add(1, Relaxed);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, held until its reset.
    let dest = unsafe { std::slice::from_raw_parts_mut(dest, size as usize) };
    crate::host::read_title(source as *const u8, dest)
        .then(|| ConstSource::Buffer(buffer.to_owned(), offset))
}

/// The card copy `copy` of a constant view of `size` bytes at `address`,
/// given its refresh: read where it lies when that is 256-aligned with the
/// room the view needs (as the console reads it, ordered by the title's
/// barriers); else, inside a piece no program writes, its system copy
/// read now ([`from_piece`]); else copied on the card into the list's
/// constants. `tally` picks the counters of the path that found the copy.
fn from_card(
    list: &HostList,
    copy: &Arc<Shadow>,
    address: u64,
    size: u32,
    tally: usize,
) -> Option<ConstSource> {
    let bytes_n = u64::from(size);
    copy.refresh(
        list,
        address,
        bytes_n,
        Ask::sized(askwhy::Who::TableCbv, bytes_n),
    );
    let room = bytes_n.next_multiple_of(256);
    let why = if !copy.gpu(address).is_multiple_of(256) {
        let title_aligned = address.is_multiple_of(256);
        if title_aligned {
            TALLY[7].fetch_add(1, Relaxed);
        }
        if copy.pieces_buffer() {
            TALLY[8].fetch_add(1, Relaxed);
            if let Some(source) = from_piece(list, address, size) {
                TALLY[9].fetch_add(1, Relaxed);
                return Some(source);
            }
        }
        TALLY[tally + 1].fetch_add(1, Relaxed);
        "its copy starts off a 256-byte boundary of the card buffer"
    } else if copy.room(address) < room {
        TALLY[tally + 2].fetch_add(1, Relaxed);
        "the card buffer ends before the view's room"
    } else if let Some(offset) = copy.offset_in(address).filter(|at| at.is_multiple_of(256)) {
        TALLY[tally].fetch_add(1, Relaxed);
        return Some(ConstSource::Buffer(copy.buffer.clone(), offset));
    } else {
        "its offset in the card buffer is off 256 bytes"
    };
    name_first_copies(copy, address, size, why);
    let (buffer, at) = list.card_constant_slot(copy, address, bytes_n)?;
    Some(ConstSource::Buffer(buffer, at))
}

/// Logs the first card copies made in each 64 KiB of title memory (32 at
/// most): what the title keeps there tells what would let the view be read
/// in place.
fn name_first_copies(copy: &Shadow, address: u64, size: u32, why: &str) {
    static PAGES_NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let (start, span) = copy.span();
    let page = address >> 16;
    let mut pages = PAGES_NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if pages.len() >= 32 || pages.contains(&page) {
        return;
    }
    pages.push(page);
    let offset_in_copy = address - start;
    tracing::debug!(
        "constant view: copied on the card ({why}): title {address:#x}, {size} bytes, {offset_in_copy:#x} bytes into \
         the copy of {start:#x}+{span:#x}"
    );
}

/// Where a table's constant view of `size` bytes at `address` is read from
/// in a draw of `list`, in order of preference:
/// 1. the fed heap (`crate::heapfeed`) through the heap view of `host`, or
///    its card buffer in place;
/// 2. the card copy, for memory only flights' shaders write;
/// 3. the card copy, for memory the GPU owns or inside a piece;
/// 4. the list's scratch memory, filled from title memory at submission.
///
/// None only without scratch memory.
pub(super) fn table_constants(
    list: &HostList,
    host: &HostHeap,
    memo: &mut FindAnswers,
    in_place: &mut u64,
    address: u64,
    size: u32,
) -> Option<ConstSource> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat as ds;
    let bytes_n = u64::from(size);
    let (from, to) = (address as usize, address as usize + size as usize);
    // The fed heap's bytes are complete before the list is closed, and its
    // submission waits for their copies; asking for a refresh moves no bytes
    // and stands as the list's read of that memory.
    if let Some(fed) = crate::heapfeed::copy_holding(address, bytes_n).filter(|c| c.fed()) {
        if let Some(sixteens) = host.heap_view(address, size) {
            fed.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            *in_place += 1;
            #[cfg(feature = "diagnostics")]
            ds::add(
                ds::CONSTANTS_OFF_256,
                u64::from(!address.is_multiple_of(256)),
            );
            return Some(ConstSource::HeapView(sixteens));
        }
        // No heap view: the card buffer in place when aligned with room,
        // as a root view; else filled from title memory below.
        if fed.room(address) >= bytes_n.next_multiple_of(256)
            && let Some(offset) = fed.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            fed.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            return Some(ConstSource::Buffer(fed.buffer.clone(), offset));
        }
        #[cfg(feature = "diagnostics")]
        ds::add(ds::CONSTANTS_NOT_VIEWED, 1);
    }
    if crate::host::sending_ahead()
        && crate::host::flights_write(from, to)
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && !copy.writes_stay()
        && crate::host::flights_write_only(copy, from, to)
        && let Some(source) = from_card(list, copy, address, size, 0)
    {
        return Some(source);
    }
    if (crate::regions::owned(from, size as usize) || crate::pieces::holds(address, bytes_n))
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && copy.owned()
        && let Some(source) = from_card(list, copy, address, size, 3)
    {
        return Some(source);
    }
    if crate::regions::touches_owned(from, size as usize) {
        crate::regions::refused(crate::regions::FellBack::Constants, from, size as usize);
    }
    let (buffer, offset, _, fill_at) = list.scratch_view(bytes_n)?;
    let (title_bytes, span) = (address as *const u8, size as usize);
    list.defer_fill(
        fill_at,
        title_bytes,
        span,
        crate::host::StepSource::TableFill,
    );
    #[cfg(feature = "diagnostics")]
    ds::add(ds::CONSTANTS_FILLED, 1);
    Some(ConstSource::Buffer(buffer.to_owned(), offset))
}

/// The word for a table entry whose record carries fed-heap bytes
/// (`crate::descriptor::stage::fed_bytes_of`): their place in the heap
/// view (`pegasus_shader::emit::BYTES_IN_HEAP`), with the list's read of
/// them noted as for constants. Nothing is made or held and the word stands
/// with the list. None for any other record, or bytes the heap view does
/// not show; such an entry is an ordinary view.
#[inline]
pub(super) fn bytes_word(
    list: &HostList,
    host: &HostHeap,
    record: &crate::descriptor::SlotRecord,
) -> Option<u32> {
    let (at, bytes_n) = crate::descriptor::stage::fed_bytes_of(record)?;
    let place = host.heap_view(at, bytes_n)?;
    let bytes = u64::from(bytes_n);
    let fed = crate::heapfeed::copy_holding(at, bytes)?;
    fed.refresh(list, at, bytes, Ask::sized(askwhy::Who::TableSrv, bytes));
    Some(place | pegasus_shader::emit::BYTES_IN_HEAP)
}
