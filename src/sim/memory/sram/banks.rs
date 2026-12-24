//! Logical channels (banks) of the on-chip SRAM.
//!
//! A bank is a *logical* channel: it decodes its own address range and can be
//! read or written in the same cycle as the others, while requests that land on
//! the same bank are serialised. Ports only widen one bank; they do not add
//! channels.

/// Bank geometry plus the scratch space needed to score a cycle's accesses.
pub(crate) struct Banks {
    count: usize,
    width_b: u64,
    ports: u64,
    /// Reused histogram of per-bank loads, sized `count`.
    load: Vec<u32>,
    /// Reused list of the distinct bank words one cycle touches.
    words: Vec<u64>,
}

/// Outcome of scoring one array cycle's accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CycleCost {
    /// Cycles the access set needs (>= 1).
    pub cycles: u64,
    /// Requests served by the busiest bank.
    pub peak_load: usize,
    /// Distinct banks touched.
    pub touched: usize,
}

impl Banks {
    pub(crate) fn new(count: usize, width_b: usize, ports: usize) -> Self {
        Self {
            count: count.max(1),
            width_b: width_b.max(1) as u64,
            ports: ports.max(1) as u64,
            load: vec![0; count.max(1)],
            words: Vec::with_capacity(64),
        }
    }

    /// Bytes all banks deliver per cycle when conflict-free.
    pub(crate) fn bandwidth(&self) -> u64 {
        self.count as u64 * self.width_b * self.ports
    }

    /// Score every access issued in one array cycle.
    ///
    /// Accesses are collapsed onto distinct bank *words* first: several PEs
    /// reading different elements of one word share a single SRAM access (that
    /// is what the array's row/column broadcast means). A bank then serves
    /// `ports` words per cycle, so the cycle takes `max_b ceil(load_b / ports)`
    /// — `1` when the accesses spread out over distinct banks.
    pub(crate) fn score(&mut self, addrs: &[u64]) -> CycleCost {
        if addrs.is_empty() {
            return CycleCost {
                cycles: 1,
                peak_load: 0,
                touched: 0,
            };
        }
        self.words.clear();
        self.words.extend(addrs.iter().map(|&a| a / self.width_b));
        self.words.sort_unstable();
        self.words.dedup();

        let mut touched = 0usize;
        for i in 0..self.words.len() {
            let b = (self.words[i] % self.count as u64) as usize;
            if self.load[b] == 0 {
                touched += 1;
            }
            self.load[b] += 1;
        }
        let mut cycles = 1u64;
        let mut peak = 0usize;
        for &n in self.load.iter() {
            if n > 0 {
                let n = n as usize;
                peak = peak.max(n);
                let need = (n as u64).div_ceil(self.ports);
                cycles = cycles.max(need);
            }
        }
        for n in self.load.iter_mut() {
            *n = 0;
        }
        CycleCost {
            cycles,
            peak_load: peak,
            touched,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_words_hit_distinct_banks() {
        let mut b = Banks::new(8, 16, 1);
        let addrs: Vec<u64> = (0..8).map(|i| i * 16).collect();
        let cost = b.score(&addrs);
        assert_eq!(cost.cycles, 1);
        assert_eq!(cost.touched, 8);
        assert_eq!(cost.peak_load, 1);
    }

    #[test]
    fn same_bank_serialises() {
        let mut b = Banks::new(8, 16, 1);
        // Stride of 8 words = 128 B lands on the same bank eight times.
        let addrs: Vec<u64> = (0..8).map(|i| i * 128).collect();
        let cost = b.score(&addrs);
        assert_eq!(cost.touched, 1);
        assert_eq!(cost.cycles, 8);
    }

    #[test]
    fn ports_widen_one_bank() {
        let mut b = Banks::new(8, 16, 2);
        // Four distinct words that all land in bank 0.
        let addrs = vec![0u64, 128, 256, 384];
        let cost = b.score(&addrs);
        assert_eq!(cost.cycles, 2);
        assert_eq!(cost.peak_load, 4);
    }

    #[test]
    fn elements_sharing_a_word_are_one_access() {
        let mut b = Banks::new(8, 16, 1);
        // Four fp32 elements inside one 16 B word.
        let cost = b.score(&[0u64, 4, 8, 12]);
        assert_eq!(cost.cycles, 1);
        assert_eq!(cost.touched, 1);
        assert_eq!(cost.peak_load, 1);
    }

    #[test]
    fn empty_cycle_costs_nothing_extra() {
        let mut b = Banks::new(4, 16, 1);
        assert_eq!(b.score(&[]).cycles, 1);
    }
}
