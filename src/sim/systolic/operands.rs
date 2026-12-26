//! Operand matrices of a GEMM, laid out the way SCALE-Sim builds them.
//!
//! `ifmap` is `A (M x K)`, `filter` is `B (K x N)` and `ofmap` is `C (M x N)`.
//! Every cell holds an *element id*: a dense index that doubles as the
//! element's address in the memory hierarchy, so the demand matrices can be
//! turned into SRAM/DRAM traffic without a separate address map.

use ndarray::Array2;

use crate::workload::{BatchedGemm, Gemm};

/// Where each operand's window starts in the element-id space.
///
/// One GEMM uses [`Bases::dense`]; a batched run gives every batch its own
/// three windows ([`Bases::batch`]) so that batch `b + 1` cannot hit a cache
/// line that batch `b` left behind unless the caller asked for shared weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Bases {
    pub(crate) ifmap: i64,
    pub(crate) filter: i64,
    pub(crate) ofmap: i64,
}

impl Bases {
    /// The single-GEMM layout: `[A, W, C]` packed back to back from zero.
    pub(crate) fn dense(gemm: Gemm) -> Self {
        let (m, n, k) = (gemm.m as i64, gemm.n as i64, gemm.k as i64);
        Self {
            ifmap: 0,
            filter: m * k,
            ofmap: m * k + k * n,
        }
    }

    /// Window of batch `index` in a batched run.
    ///
    /// Activations and outputs are per batch, so their windows advance with the
    /// index. The weight window stays put when the batches share one tile and
    /// advances otherwise; the layout of the three spans is otherwise the same
    /// `[A, W, C]` order, so the element ids remain disjoint and non-negative
    /// (the demand matrices use `-1` as the bubble marker).
    pub(crate) fn batch(index: usize, batch: &BatchedGemm) -> Self {
        let (m, n, k) = (
            batch.gemm.m as i64,
            batch.gemm.n as i64,
            batch.gemm.k as i64,
        );
        let i = index as i64;
        let batches = batch.batches as i64;
        let ifmap_span = batches * m * k;
        let filter_span = if batch.share_weights {
            k * n
        } else {
            batches * k * n
        };
        let filter = ifmap_span + if batch.share_weights { 0 } else { i * k * n };
        Self {
            ifmap: i * m * k,
            filter,
            ofmap: ifmap_span + filter_span + i * m * n,
        }
    }
}

/// The three operand matrices of a dense GEMM.
pub(crate) struct Operands {
    /// `A`, `M x K`.
    pub(crate) ifmap: Array2<i64>,
    /// `B`, `K x N`.
    pub(crate) filter: Array2<i64>,
    /// `C`, `M x N`.
    pub(crate) ofmap: Array2<i64>,
}

impl Operands {
    /// Dense `M x N x K` GEMM operands with element ids `0..elem_count`.
    #[cfg(test)]
    pub(crate) fn gemm(m: usize, n: usize, k: usize) -> Self {
        Self::with_bases(m, n, k, Bases::dense(Gemm::new(m, n, k)))
    }

    /// The same matrices, shifted so that each operand starts at its own base.
    ///
    /// Used by a batched run: every batch owns a disjoint window, so the demand
    /// matrices and the memory hierarchy agree on which element is which.
    pub(crate) fn with_bases(m: usize, n: usize, k: usize, bases: Bases) -> Self {
        let ifmap = Array2::from_shape_fn((m, k), |(i, j)| bases.ifmap + (i * k + j) as i64);
        let filter = Array2::from_shape_fn((k, n), |(i, j)| bases.filter + (i * n + j) as i64);
        let ofmap = Array2::from_shape_fn((m, n), |(i, j)| bases.ofmap + (i * n + j) as i64);
        Self {
            ifmap,
            filter,
            ofmap,
        }
    }

    /// Number of elements each operand holds, in `(ifmap, filter, ofmap)` order.
    #[cfg(test)]
    pub(crate) fn sizes(&self) -> (usize, usize, usize) {
        (self.ifmap.len(), self.filter.len(), self.ofmap.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_dense() {
        let op = Operands::gemm(3, 4, 5);
        let (a, b, c) = op.sizes();
        assert_eq!((a, b, c), (15, 20, 12));
        let mut ids: Vec<i64> = Vec::new();
        ids.extend(op.ifmap.iter().copied());
        ids.extend(op.filter.iter().copied());
        ids.extend(op.ofmap.iter().copied());
        ids.sort_unstable();
        let expected: Vec<i64> = (0..(a + b + c) as i64).collect();
        assert_eq!(ids, expected);
    }

    #[test]
    fn shifted_ids_stay_disjoint() {
        let gemm = Gemm::new(3, 4, 5);
        let op = Operands::with_bases(3, 4, 5, Bases::batch(1, &BatchedGemm::new(2, gemm, true)));
        let mut ids: Vec<i64> = Vec::new();
        ids.extend(op.ifmap.iter().copied());
        ids.extend(op.filter.iter().copied());
        ids.extend(op.ofmap.iter().copied());
        // Batch 1 starts after batch 0's activation window.
        assert_eq!(op.ifmap[[0, 0]], 15);
        assert!(ids.iter().all(|&id| id >= 0));
    }
}
