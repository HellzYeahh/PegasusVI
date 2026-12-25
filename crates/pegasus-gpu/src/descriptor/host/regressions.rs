//! Cases carried over from the host heaps' tests before the rewrite. Every
//! case and every assertion is still here; they now go through the
//! rewritten functions.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::View;
use super::classify::{view_kind, view_stride};
use super::nulls::{buffer_write_desc, kind, kind_for, raw_write, write_kind};
use super::ring::{Taken, give_back};

/// An unordered buffer view with these format, stride and flags words over
/// 64 elements (the other words: buffer dimension, first element 0, no
/// counter).
fn uav_of(format: u32, stride: u32, flags: u32) -> View {
    View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]))
}

/// A typed buffer shader view in `format` over 64 elements, with the usual
/// component mapping.
fn srv_of(format: u32) -> View {
    View::Shader(0, Some([format, 1, 0x1688, 0, 0, 0, 64, 0, 0, 0]))
}

/// The empty unordered buffer view that would replace `standing_for`.
fn null_for_uav(standing_for: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    buffer_write_desc(raw_write(standing_for))
}

/// Ring bookkeeping with these taken flags and the search starting at 0.
fn taken_flags(slots: Vec<bool>) -> Mutex<Taken> {
    Mutex::new(Taken::from_flags(&slots))
}

/// Whether `null` is a raw buffer view, after checking it is well formed:
/// a buffer view, R32_TYPELESS with elements when raw, with a format when
/// typed.
fn checked_raw(null: D3D12_UNORDERED_ACCESS_VIEW_DESC) -> bool {
    assert_eq!(null.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
    // SAFETY: the view is a buffer view, so this is the live member.
    let member = unsafe { null.Anonymous.Buffer };
    let flagged_raw = member.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if !flagged_raw {
        assert_ne!(
            null.Format, DXGI_FORMAT_UNKNOWN,
            "a typed view has a format"
        );
        return false;
    }
    assert_eq!(
        null.Format, DXGI_FORMAT_R32_TYPELESS,
        "a raw view is R32_TYPELESS"
    );
    assert!(member.NumElements > 0);
    true
}

/// The empty unordered buffer view standing in for a view matches how that
/// view itself would be built: raw for raw and structured views (the host
/// builds those raw and shaders read them through raw handles), typed for
/// typed ones. GPU-based validation complains about a typed null under a
/// raw handle ("UAV Dimension Expected: RawBuffer, In Descriptor:
/// TypedBuffer").
#[test]
fn null_uav_matches_raw_or_typed_kind_of_its_view() {
    let placed_uav = |format, stride, flags| {
        let mut dwords = [0u32; 16];
        dwords[..10].copy_from_slice(&[format, 1, 0, 0, 64, stride, 0, 0, flags, 0]);
        let mut shape = [0u32; 14];
        shape[0] = 1;
        View::Placed(true, shape, dwords)
    };
    assert!(
        checked_raw(null_for_uav(&uav_of(39, 0, 1))),
        "raw (R32_TYPELESS, RAW)"
    );
    assert!(checked_raw(null_for_uav(&uav_of(0, 16, 0))), "structured");
    assert!(
        checked_raw(null_for_uav(&placed_uav(39, 0, 1))),
        "placed raw"
    );
    assert!(
        checked_raw(null_for_uav(&placed_uav(0, 8, 0))),
        "placed structured"
    );
    assert!(
        !checked_raw(null_for_uav(&uav_of(42, 0, 0))),
        "typed R32_UINT"
    );
    assert!(
        !checked_raw(null_for_uav(&uav_of(2, 0, 0))),
        "typed R32G32B32A32_FLOAT"
    );
    // Raw and typed nulls count as different kinds, so a slot holding one
    // is rewritten when the title puts the other kind there.
    assert_ne!(kind_for(&uav_of(39, 0, 1)), kind_for(&uav_of(42, 0, 0)));
    assert_eq!(kind_for(&uav_of(0, 16, 0)), kind_for(&uav_of(39, 0, 1)));
    assert_eq!(kind_for(&uav_of(2, 0, 0)), kind_for(&uav_of(42, 0, 0)));
    // With no description at all (a bare `View::Unordered(.., None)` over a
    // buffer), both the null and the slot's null kind are the raw ones.
    let undescribed = View::Unordered(0, 0, None);
    assert!(checked_raw(null_for_uav(&undescribed)), "no description");
    assert_eq!(write_kind(raw_write(&undescribed)), kind::BUFFER_RAW_WRITE);
    assert_eq!(
        write_kind(raw_write(&uav_of(39, 0, 1))),
        kind::BUFFER_RAW_WRITE
    );
    assert_eq!(
        write_kind(raw_write(&uav_of(42, 0, 0))),
        kind::BUFFER_TYPED_WRITE
    );
}

/// When a slot is given back and immediately claimed again, the new
/// claimant's resource survives: the release removes the old resource
/// before the slot shows as free, never the new one afterwards. One slot,
/// two threads, many rounds.
#[test]
fn reclaimed_slot_keeps_its_new_owners_resource() {
    use std::sync::{Arc, Barrier};
    const ROUND_COUNT: usize = 20_000;
    let ring = Arc::new(taken_flags(vec![true]));
    let cells: Arc<Vec<Mutex<Option<usize>>>> = Arc::new(vec![Mutex::new(None)]);
    let sync = Arc::new(Barrier::new(2));
    let giver = std::thread::spawn({
        let (ring, cells, sync) = (ring.clone(), cells.clone(), sync.clone());
        move || {
            let mut gone = Vec::new();
            for round in 0..ROUND_COUNT {
                // Claimed, holding this round's old resource (an even id).
                *cells[0].lock().unwrap() = Some(2 * round);
                ring.lock().unwrap().set_taken(0);
                sync.wait();
                let mut freed = 0u32;
                gone.extend(give_back(&ring, &cells, 0, 1, 0, 1, |n| freed = n));
                assert_eq!(freed, 1);
                sync.wait();
                // Let the claimant check the slot before moving on.
                sync.wait();
            }
            gone
        }
    });
    let mut stolen = 0;
    for round in 0..ROUND_COUNT {
        sync.wait();
        // Spin until the slot shows free, claim it, and store a new resource
        // (an odd id).
        while !{
            let mut flags = ring.lock().unwrap();
            let is_free = !flags.is_taken(0);
            if is_free {
                flags.set_taken(0);
            }
            is_free
        } {
            std::hint::spin_loop();
        }
        let mine = 2 * round + 1;
        let previous = cells[0].lock().unwrap().replace(mine);
        assert_ne!(previous, Some(mine));
        sync.wait();
        if *cells[0].lock().unwrap() != Some(mine) {
            stolen += 1;
        }
        sync.wait();
    }
    let gone = giver.join().unwrap();
    assert_eq!(stolen, 0, "the new taker's resource was taken from it");
    assert!(
        gone.iter().all(|id| id % 2 == 0),
        "a new taker's resource was retired"
    );
    // Each old resource leaves at most once: through the release, or not at
    // all when the claimant got the slot's lock first.
    assert!(gone.len() <= ROUND_COUNT);
}

/// Only taken slots are cleared and counted; a range running past the
/// dynamic slots, or overflowing, stops at their end.
#[test]
fn give_back_clears_and_counts_taken_slots_only() {
    let ring = taken_flags(vec![true, false, true, true]);
    let cells: Vec<Mutex<Option<u32>>> = (0..6).map(|n| Mutex::new(Some(n))).collect();
    let mut freed = 0u32;
    let out = give_back(&ring, &cells, 2, 4, 0, 3, |n| freed = n);
    assert_eq!((freed, out), (2, vec![2, 4]));
    assert_eq!(
        *cells[3].lock().unwrap(),
        Some(3),
        "a free slot keeps what it had"
    );
    assert_eq!(ring.lock().unwrap().to_flags(), [false, false, false, true]);
    let out = give_back(&ring, &cells, 2, 4, 3, u32::MAX, |n| freed = n);
    assert_eq!((freed, out), (1, vec![5]));
    let out = give_back(&ring, &cells, 2, 4, 9, 1, |_| {
        panic!("nothing to give back")
    });
    assert!(out.is_empty());
}

/// In the stride table, typed buffer views with integer formats carry a
/// mark; float, normalized, raw and structured views do not, and the mark
/// does not disturb the stride bits. (Following cool_fox's 9a6c829d6.)
#[test]
fn integer_formats_get_stride_table_marks() {
    use pegasus_shader::emit::VIEW_INTEGER as INT;
    use pegasus_shader::emit::VIEW_SIGNED as SIGNED;
    use pegasus_shader::emit::VIEW_STRIDE_BITS as STRIDE_BITS;
    let marks = |view: View| view_kind(&view);
    assert_eq!(marks(uav_of(12, 0, 0)), INT, "R16G16B16A16_UINT");
    assert_eq!(marks(uav_of(57, 0, 0)), INT, "R16_UINT");
    assert_eq!(marks(uav_of(59, 0, 0)), INT | SIGNED, "R16_SINT");
    assert_eq!(marks(uav_of(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
    assert_eq!(marks(uav_of(58, 0, 0)), 0, "R16_SNORM");
    assert_eq!(marks(uav_of(39, 0, 1)), 0, "raw");
    assert_eq!(marks(uav_of(0, 16, 0)), 0, "structured");
    assert_eq!(marks(View::Constant(0, 256)), 0, "constant");
    assert_eq!(view_stride(&uav_of(12, 0, 0)), Some(8));
    assert_eq!(marks(srv_of(12)), INT, "an SRV of R16G16B16A16_UINT");
    assert_eq!(view_stride(&srv_of(12)), Some(8));
    // The dword a shader reads: stride bits with the marks above them.
    let sint = uav_of(59, 0, 0);
    let dword = view_stride(&sint).unwrap_or(0) | view_kind(&sint);
    assert_eq!(dword & STRIDE_BITS, 2, "R16_SINT's stride under the marks");
    assert_eq!(STRIDE_BITS & (INT | SIGNED), 0);
}

/// The stride table entry `note_buffer` stores is the stride with the
/// integer marks on top, plus a flag for whether the view is a buffer view
/// at all.
#[test]
fn the_stride_entry_joins_stride_and_marks() {
    use super::classify::stride_entry;
    let placed_buffer = {
        let mut dwords = [0u32; 16];
        dwords[..10].copy_from_slice(&[0, 1, 0x1688, 0, 0, 0, 4, 24, 0, 0]);
        let mut shape = [0u32; 14];
        shape[0] = 1;
        View::Placed(false, shape, dwords)
    };
    let cases = [
        uav_of(12, 0, 0),
        uav_of(59, 0, 0),
        uav_of(39, 0, 1),
        uav_of(0, 16, 0),
        uav_of(10, 0, 0),
        srv_of(12),
        srv_of(28),
        View::Shader(0, Some([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])),
        placed_buffer,
        View::Constant(0, 256),
        View::Sampler([0; 13]),
    ];
    for case in &cases {
        let stride = view_stride(case);
        let want = (stride.unwrap_or(0) | view_kind(case), stride.is_some());
        assert_eq!(stride_entry(Some(case)), want, "{case:?}");
    }
    assert_eq!(stride_entry(None), (0, false));
}
