//! Augmented AVL interval tree tracking in-flight DirectStorage memory destinations.
//!
//! The streaming pager queries destination overlap while holding its allocator
//! lock before recycling memory blocks. Storing half-open byte intervals
//! `[start, end)` in an AVL tree augmented with subtree `max_end` keeps insert,
//! delete, and overlap queries strictly `O(log n)` without walking queued reads,
//! while supporting duplicate and overlapping destination ranges via per-node
//! reference counts.

use std::cmp::Ordering;

#[derive(Debug)]
struct IntervalNode {
    start: usize,
    end: usize,
    multiplicity: usize,
    max_end: usize,
    height: u8,
    left: Option<Box<IntervalNode>>,
    right: Option<Box<IntervalNode>>,
}

impl IntervalNode {
    fn leaf(start: usize, end: usize) -> Box<Self> {
        Box::new(Self {
            start,
            end,
            multiplicity: 1,
            max_end: end,
            height: 1,
            left: None,
            right: None,
        })
    }

    #[inline]
    fn key(&self) -> (usize, usize) {
        (self.start, self.end)
    }

    #[inline]
    fn recompute(&mut self) {
        let lh = subtree_height(&self.left);
        let rh = subtree_height(&self.right);
        self.height = (lh.max(rh) + 1) as u8;
        self.max_end = self
            .end
            .max(subtree_max_end(&self.left))
            .max(subtree_max_end(&self.right));
    }

    #[inline]
    fn skew(&self) -> i32 {
        subtree_height(&self.left) - subtree_height(&self.right)
    }
}

#[inline]
fn subtree_height(link: &Option<Box<IntervalNode>>) -> i32 {
    link.as_deref().map_or(0, |node| i32::from(node.height))
}

#[inline]
fn subtree_max_end(link: &Option<Box<IntervalNode>>) -> usize {
    link.as_deref().map_or(0, |node| node.max_end)
}

#[inline]
fn normalize_interval(base: usize, byte_len: usize) -> (usize, usize) {
    let extent = byte_len.max(1);
    (base, base.saturating_add(extent))
}

fn rotate_left(mut root: Box<IntervalNode>) -> Box<IntervalNode> {
    let mut pivot = root.right.take().expect("left rotation needs right child");
    root.right = pivot.left.take();
    root.recompute();
    pivot.left = Some(root);
    pivot.recompute();
    pivot
}

fn rotate_right(mut root: Box<IntervalNode>) -> Box<IntervalNode> {
    let mut pivot = root.left.take().expect("right rotation needs left child");
    root.left = pivot.right.take();
    root.recompute();
    pivot.right = Some(root);
    pivot.recompute();
    pivot
}

fn rebalance(mut node: Box<IntervalNode>) -> Box<IntervalNode> {
    node.recompute();
    let balance = node.skew();
    if balance > 1 {
        if node.left.as_deref().is_some_and(|l| l.skew() < 0) {
            let left = node.left.take().expect("left child present when skew > 1");
            node.left = Some(rotate_left(left));
        }
        return rotate_right(node);
    }
    if balance < -1 {
        if node.right.as_deref().is_some_and(|r| r.skew() > 0) {
            let right = node
                .right
                .take()
                .expect("right child present when skew < -1");
            node.right = Some(rotate_right(right));
        }
        return rotate_left(node);
    }
    node
}

fn insert_interval(link: Option<Box<IntervalNode>>, start: usize, end: usize) -> Box<IntervalNode> {
    let Some(mut node) = link else {
        return IntervalNode::leaf(start, end);
    };
    match (start, end).cmp(&node.key()) {
        Ordering::Equal => {
            node.multiplicity += 1;
            node
        }
        Ordering::Less => {
            node.left = Some(insert_interval(node.left.take(), start, end));
            rebalance(node)
        }
        Ordering::Greater => {
            node.right = Some(insert_interval(node.right.take(), start, end));
            rebalance(node)
        }
    }
}

fn pop_min_node(mut node: Box<IntervalNode>) -> (Option<Box<IntervalNode>>, Box<IntervalNode>) {
    if node.left.is_none() {
        let right = node.right.take();
        return (right, node);
    }
    let left = node.left.take().expect("left child checked non-empty");
    let (updated_left, smallest) = pop_min_node(left);
    node.left = updated_left;
    (Some(rebalance(node)), smallest)
}

fn remove_interval(
    link: Option<Box<IntervalNode>>,
    start: usize,
    end: usize,
) -> Option<Box<IntervalNode>> {
    let mut node = link?;
    match (start, end).cmp(&node.key()) {
        Ordering::Less => {
            node.left = remove_interval(node.left.take(), start, end);
            Some(rebalance(node))
        }
        Ordering::Greater => {
            node.right = remove_interval(node.right.take(), start, end);
            Some(rebalance(node))
        }
        Ordering::Equal => {
            if node.multiplicity > 1 {
                node.multiplicity -= 1;
                return Some(node);
            }
            match (node.left.take(), node.right.take()) {
                (None, right) => right,
                (left, None) => left,
                (Some(left), Some(right)) => {
                    let (updated_right, mut successor) = pop_min_node(right);
                    successor.left = Some(left);
                    successor.right = updated_right;
                    Some(rebalance(successor))
                }
            }
        }
    }
}

/// Multiset index of active destination address intervals.
#[derive(Default)]
pub(super) struct Destinations {
    root: Option<Box<IntervalNode>>,
}

impl Destinations {
    /// Registers an active address-space destination `(base_addr, byte_len)`.
    pub(super) fn add(&mut self, range: Option<(usize, usize)>) {
        let Some((base, byte_len)) = range else {
            return;
        };
        let (start, end) = normalize_interval(base, byte_len);
        self.root = Some(insert_interval(self.root.take(), start, end));
    }

    /// Unregisters one occurrence of `(base_addr, byte_len)` once landed or cancelled.
    pub(super) fn remove(&mut self, range: Option<(usize, usize)>) {
        let Some((base, byte_len)) = range else {
            return;
        };
        let (start, end) = normalize_interval(base, byte_len);
        self.root = remove_interval(self.root.take(), start, end);
    }

    /// Returns `true` if any active destination interval overlaps `[base, base + max(byte_len, 1))`.
    pub(super) fn meets(&self, base: usize, byte_len: usize) -> bool {
        let (q_start, q_end) = normalize_interval(base, byte_len);
        let mut cursor = self.root.as_deref();
        while let Some(node) = cursor {
            if node.max_end <= q_start {
                return false;
            }
            if node.start < q_end && q_start < node.end {
                return true;
            }
            // By the CLRS interval-tree property, if `left.max_end > q_start`
            // then either an overlap exists in `left` or every node in `right`
            // starts at or beyond `q_end`.
            cursor = if node.left.as_deref().is_some_and(|l| l.max_end > q_start) {
                node.left.as_deref()
            } else if node.start < q_end {
                node.right.as_deref()
            } else {
                None
            };
        }
        false
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.root.is_none()
    }
}

// Interval tree unit tests (AVL invariants and reference oracle equivalence).
#[cfg(test)]
mod interval_tests {
    use super::{Destinations, IntervalNode, subtree_height, subtree_max_end};

    fn linear_overlaps(active: &[(usize, usize)], base: usize, byte_len: usize) -> bool {
        let q_end = base.saturating_add(byte_len.max(1));
        active.iter().any(|&(a, n)| {
            let b = a.saturating_add(n.max(1));
            a < q_end && base < b
        })
    }

    fn verify_avl_invariants(link: &Option<Box<IntervalNode>>) {
        let Some(node) = link.as_deref() else {
            return;
        };
        verify_avl_invariants(&node.left);
        verify_avl_invariants(&node.right);
        assert!(node.multiplicity >= 1);
        let lh = subtree_height(&node.left);
        let rh = subtree_height(&node.right);
        assert!((lh - rh).abs() <= 1, "unbalanced AVL node");
        assert_eq!(i32::from(node.height), lh.max(rh) + 1);
        let expected_max = node
            .end
            .max(subtree_max_end(&node.left))
            .max(subtree_max_end(&node.right));
        assert_eq!(node.max_end, expected_max);
    }

    #[test]
    fn duplicate_adjacent_and_saturating_intervals_match_linear_scan() {
        let mut tree = Destinations::default();
        let mut active = vec![
            (0x18000, 0x24000),
            (0x20000, 0x200),
            (0x20000, 0x200),
            (0x40000, 0),
        ];
        for &entry in &active {
            tree.add(Some(entry));
            verify_avl_invariants(&tree.root);
        }

        let probe_addrs = [
            0x17fff, 0x18000, 0x20000, 0x201ff, 0x20200, 0x3bfff, 0x3c000, 0x40000, 0x40001,
        ];
        let probe_lens = [0, 1, 0x10000];

        loop {
            for &addr in &probe_addrs {
                for &len in &probe_lens {
                    assert_eq!(
                        tree.meets(addr, len),
                        linear_overlaps(&active, addr, len),
                        "addr={addr:#x} len={len:#x} remaining={}",
                        active.len()
                    );
                }
            }
            if active.is_empty() {
                break;
            }
            let gone = active.remove(0);
            tree.remove(Some(gone));
            verify_avl_invariants(&tree.root);
        }

        assert!(tree.is_empty());

        // High-address saturation must never wrap or false-positive at address 0.
        tree.add(Some((usize::MAX - 5, u32::MAX as usize)));
        assert!(tree.meets(usize::MAX - 1, 0));
        assert!(!tree.meets(0, 1));
        tree.remove(Some((usize::MAX - 5, u32::MAX as usize)));
        assert!(tree.is_empty());
    }

    #[test]
    fn randomized_stream_batches_match_reference_oracle() {
        let mut prng_state = 0x5EED_91A7_1234_5678u64;
        let mut next_u64 = || {
            prng_state = prng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = prng_state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        };

        let mut tree = Destinations::default();
        let mut active: Vec<(usize, usize)> = Vec::new();

        for _ in 0..600 {
            let base = (next_u64() as usize) % (128 << 20);
            let len = 4096usize << ((next_u64() as usize) % 8);
            tree.add(Some((base, len)));
            active.push((base, len));
        }
        verify_avl_invariants(&tree.root);

        for step in 0..2048 {
            let q_addr = ((next_u64() as usize) % 4096) << 15;
            let q_len = 65536usize << ((next_u64() as usize) % 3);
            assert_eq!(
                tree.meets(q_addr, q_len),
                linear_overlaps(&active, q_addr, q_len)
            );
            if step % 8 == 0 && !active.is_empty() {
                let victim_idx = (next_u64() as usize) % active.len();
                let removed = active.swap_remove(victim_idx);
                tree.remove(Some(removed));
            }
        }
        verify_avl_invariants(&tree.root);

        for entry in active.drain(..) {
            tree.remove(Some(entry));
        }
        assert!(tree.is_empty());
    }
}
