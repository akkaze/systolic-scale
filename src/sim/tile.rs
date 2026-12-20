//! Tile geometry.

/// Tag used for the final write-back of `C`.
pub(crate) const TAG_OUTPUT: u64 = u64::MAX;

/// Bit set on per-tile partial-sum write-back tags.
pub(crate) const TAG_PARTIAL: u64 = 1 << 60;

/// One output tile of the blocked GEMM.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tile {
    /// Tag identifying this tile's in-flight requests.
    pub(crate) id: u64,
    /// K-block index (used for partial-sum write-back).
    pub(crate) kt: usize,
    pub(crate) m_len: usize,
    pub(crate) n_len: usize,
    pub(crate) k_len: usize,
    /// Cache keys for the A, B and C tiles.
    pub(crate) a_key: u64,
    pub(crate) b_key: u64,
    pub(crate) c_key: u64,
}

/// Encode `(kind, i, j)` into a unique tile key.
pub(crate) fn encode(kind: u64, i: usize, j: usize) -> u64 {
    (kind << 48) | ((i as u64) << 24) | (j as u64)
}
