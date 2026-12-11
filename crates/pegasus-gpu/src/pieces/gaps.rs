//! Free space: the gaps inside one large buffer, counted in 256-byte units,
//! and the open slots of the reserved address range.

use std::collections::BTreeMap;

/// The free units of one large buffer. Each gap is keyed by its first unit
/// and holds its length; two gaps never touch (a returned run is merged with
/// its neighbours).
pub(super) struct Gaps(BTreeMap<u32, u32>);

impl Gaps {
    /// One gap over all `units`.
    pub(super) fn spanning(units: u32) -> Gaps {
        Gaps(BTreeMap::from([(0, units)]))
    }

    /// Takes `want` units from the lowest gap long enough for them (first
    /// fit keeps pieces low in the buffer, so fewer chunks need memory) and
    /// returns the first unit taken.
    pub(super) fn claim(&mut self, want: u32) -> Option<u32> {
        let (start, size) = self
            .0
            .iter()
            .map(|(&start, &size)| (start, size))
            .find(|&(_, size)| size >= want)?;
        self.0.remove(&start);
        if size != want {
            self.0.insert(start + want, size - want);
        }
        Some(start)
    }

    /// Puts `count` units from `start` back, joined to the gap ending where
    /// they begin and to the one beginning where they end.
    pub(super) fn restore(&mut self, start: u32, count: u32) {
        let mut low = start;
        let mut high = start + count;
        let before = self.0.range(..start).next_back().map(|(&s, &n)| (s, n));
        if let Some((prev_start, prev_len)) = before
            && prev_start + prev_len == start
        {
            self.0.remove(&prev_start);
            low = prev_start;
        }
        if let Some(next_len) = self.0.remove(&high) {
            high += next_len;
        }
        self.0.insert(low, high - low);
    }

    /// The gaps in order, as (first unit, length).
    #[cfg(test)]
    pub(super) fn list(&self) -> Vec<(u32, u32)> {
        self.0.iter().map(|(&start, &size)| (start, size)).collect()
    }
}

/// Where `want` consecutive slots are open in `occupied`, the lowest such
/// run's first slot. `want` is at least 1.
pub(super) fn open_run(occupied: &[bool], want: u32) -> Option<u32> {
    let width = want as usize;
    let mut start = 0usize;
    while start + width <= occupied.len() {
        // Any taken slot in the window rules out every start up to it.
        match occupied[start..start + width]
            .iter()
            .rposition(|&taken| taken)
        {
            Some(last_taken) => start += last_taken + 1,
            None => return Some(start as u32),
        }
    }
    None
}
