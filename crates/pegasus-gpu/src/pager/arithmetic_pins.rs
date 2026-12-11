//! The allocator's arithmetic and searches on inputs built by hand. The pins were taken from
//! the code before its rewrite; their expected values are not to change.

use super::arena::{Resting, release_landed};
use super::blocks::{FreeBlocks, order_for, round64k};
use super::budget::pool_budget_for;
use super::slots::{first_fit, longest_free, slots_for};
use super::{WINDOW_BYTES, meets_window};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering::Relaxed;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[test]
fn a_budget_is_chosen_only_for_small_cards_when_the_launch_names_none() {
    // The launch's budget wins on any card.
    for card in [8 * GIB, 16 * GIB] {
        assert_eq!(pool_budget_for(2000 * MIB, card, card), 2000 * MIB);
    }
    // Under 10 GiB: a third of the smaller of the card and the process budget, on 64 KiB.
    assert_eq!(
        pool_budget_for(0, 8 * GIB, 8 * GIB),
        (8 * GIB / 3) & !0xFFFF
    );
    assert_eq!(pool_budget_for(0, 6 * GIB, 8 * GIB), 2 * GIB);
    // From 10 GiB, or with nothing known of the card: the title's own.
    for (process, card) in [
        (8 * GIB, 16 * GIB),
        (4 * GIB, 16 * GIB),
        (10 * GIB, 10 * GIB),
        (16 * GIB, 16 * GIB),
        (0, 0),
        (8 * GIB, 0),
    ] {
        assert_eq!(pool_budget_for(0, process, card), 0, "{process} {card}");
    }
}

#[test]
fn settling_keeps_the_resting_list_allocation_while_reads_still_land() {
    let one_page = |first_page| Resting {
        first_page,
        log2_pages: 0,
        committed_pages: 1,
    };
    let mut waiting: Vec<Resting> = Vec::with_capacity(8);
    waiting.extend((1..=4).map(one_page));
    let room = waiting.capacity();
    let mut freed = Vec::with_capacity(2);
    release_landed(
        &mut waiting,
        |entry| entry.first_page % 2 == 0,
        |entry| freed.push(entry.first_page),
    );
    freed.sort_unstable();
    assert_eq!(freed, [1, 3]);
    assert_eq!(waiting.len(), 2);
    assert!(waiting.iter().all(|entry| entry.first_page % 2 == 0));
    assert_eq!(waiting.capacity(), room);
    for _ in 0..32 {
        release_landed(
            &mut waiting,
            |_| true,
            |_| panic!("an entry whose read still lands stays"),
        );
        assert_eq!(waiting.capacity(), room);
    }
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn pin_budget_by_card() {
    let mut text = String::new();
    for physical in [
        0,
        4 * GIB,
        6 * GIB,
        8 * GIB,
        10 * GIB - 1,
        10 * GIB,
        12 * GIB,
        16 * GIB,
        24 * GIB,
        32 * GIB,
    ] {
        for process in [0, GIB, 3 * GIB + 12345, 7 * GIB, 30 * GIB] {
            for asked in [0, 1, 2 * GIB + 7] {
                text += &format!("{:#x};", pool_budget_for(asked, process, physical));
            }
        }
    }
    assert_eq!(fnv(&text), 14645528748054089056, "{text}");
}

#[test]
fn pin_small_page_slots() {
    let mut text = String::new();
    for used in 0..=u16::MAX {
        text += &format!("{:?}", longest_free(used));
        for n in 1..=16 {
            text += &format!("{:?}", first_fit(used, n));
        }
    }
    assert_eq!(fnv(&text), 15626866445840694227);
    let sizes: Vec<u32> = [
        0u64,
        1,
        4095,
        4096,
        4097,
        8192,
        65535,
        65536,
        1 << 20,
        u64::MAX,
    ]
    .iter()
    .map(|&s| slots_for(s))
    .collect();
    assert_eq!(format!("{sizes:?}"), "[1, 1, 1, 1, 2, 2, 16, 16, 16, 1]");
}

#[test]
fn pin_rounding() {
    let mut text = String::new();
    for bytes in [
        0u64,
        1,
        0xFFFF,
        0x1_0000,
        0x1_0001,
        3 << 20,
        (1 << 36) + 5,
        u64::MAX - 0xFFFE,
        u64::MAX,
    ] {
        text += &format!("{} {:#x};", order_for(bytes.min(1 << 40)), round64k(bytes));
    }
    assert_eq!(
        text,
        "0 0x0;0 0x10000;0 0x10000;0 0x10000;1 0x20000;6 0x300000;21 0x1000010000;24 0x0;24 0x0;"
    );
    assert!(!meets_window(0, 0) || WINDOW_BYTES.load(Relaxed) != 0);
}

#[test]
fn pin_buddy_blocks() {
    let mut text = String::new();
    for pages in [1u32, 3, 16, 100, 1000, (1 << 20) + 37] {
        let mut b = FreeBlocks::whole(pages);
        let free: Vec<usize> = b.by_order.iter().map(BTreeSet::len).collect();
        text += &format!("{pages}: {free:?}");
        let mut taken = Vec::new();
        for order in [0usize, 3, 1, 0, 5, 2, 0, 20, 4] {
            let at = b.take(order);
            text += &format!(" {order}->{at:?}");
            if let Some(at) = at {
                taken.push((at, order));
            }
        }
        for &(at, order) in taken.iter().rev().step_by(2) {
            b.give(at, order);
        }
        for order in [2usize, 0, 6] {
            text += &format!(" again {order}->{:?}", b.take(order));
        }
        for &(at, order) in taken.iter().skip(1).step_by(2) {
            b.give(at, order);
        }
        let free: Vec<Vec<u32>> = b
            .by_order
            .iter()
            .map(|s| s.iter().copied().take(4).collect())
            .collect();
        text += &format!(" end {free:?};");
    }
    assert_eq!(fnv(&text), 12525671093889586382, "{text}");
}
