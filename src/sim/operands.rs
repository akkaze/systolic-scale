//! Operand matrices of a GEMM, laid out the way SCALE-Sim builds them.
//!
//! `ifmap` is `A (M x K)`, `filter` is `B (K x N)` and `ofmap` is `C (M x N)`.
//! Every cell holds an *element id*: a dense index that doubles as the
//! element's address in the memory hierarchy, so the demand matrices can be
//! turned into SRAM/DRAM traffic without a separate address map.

use ndarray::Array2;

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
    pub(crate) fn gemm(m: usize, n: usize, k: usize) -> Self {
        let ifmap = Array2::from_shape_fn((m, k), |(i, j)| (i * k + j) as i64);
        let filter = Array2::from_shape_fn((k, n), |(i, j)| (m * k + i * n + j) as i64);
        let ofmap = Array2::from_shape_fn((m, n), |(i, j)| (m * k + k * n + i * n + j) as i64);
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
}
