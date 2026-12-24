//! Byte-capacity LRU cache keyed by an arbitrary `u64` element id.
//!
//! This is the capacity half of the on-chip buffer: it decides which lines stay
//! resident and therefore which accesses still have to go to DRAM. Bank timing
//! lives in [`super::Banks`].

use std::collections::HashMap;

pub(crate) struct Lru {
    capacity: u64,
    used: u64,
    clock: u64,
    entries: HashMap<u64, Entry>,
    /// Accesses that found the element resident.
    pub(crate) hits: u64,
    /// Accesses that had to bring the element in.
    pub(crate) misses: u64,
}

struct Entry {
    bytes: u64,
    last_used: u64,
}

impl Lru {
    pub(crate) fn new(capacity: u64) -> Self {
        Self {
            capacity,
            used: 0,
            clock: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Mark `id` as accessed, returning `true` on a hit.
    ///
    /// On a miss the tile is inserted (evicting least-recently-used tiles as
    /// needed). A tile larger than the whole capacity is never cached.
    pub(crate) fn access(&mut self, id: u64, bytes: u64) -> bool {
        self.clock += 1;
        if let Some(e) = self.entries.get_mut(&id) {
            e.last_used = self.clock;
            self.hits += 1;
            return true;
        }
        self.misses += 1;
        if bytes > self.capacity {
            return false;
        }
        while self.used + bytes > self.capacity {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            match victim {
                Some(k) => {
                    if let Some(e) = self.entries.remove(&k) {
                        self.used -= e.bytes;
                    }
                }
                None => break,
            }
        }
        self.entries.insert(
            id,
            Entry {
                bytes,
                last_used: self.clock,
            },
        );
        self.used += bytes;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_and_evicts() {
        let mut c = Lru::new(10);
        assert!(!c.access(1, 6));
        assert!(c.access(1, 6));
        // 1 (6B) resident; 2 (6B) evicts 1.
        assert!(!c.access(2, 6));
        assert!(c.access(2, 6));
        // 1 is gone again, and inserting it evicts 2.
        assert!(!c.access(1, 6));
        assert!(!c.access(2, 6));
    }

    #[test]
    fn oversized_is_not_cached() {
        let mut c = Lru::new(4);
        assert!(!c.access(9, 8));
        assert!(!c.access(9, 8));
    }
}
