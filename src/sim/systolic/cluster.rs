//! Cluster partitioning: one GEMM spread over independent compute clusters.
//!
//! Every cluster owns a sub-problem; the simulator runs one cluster's schedule
//! (all clusters are in lockstep, so that schedule *is* the wall clock) and
//! charges the DRAM with the aggregate traffic of all clusters. Which operand
//! gets replicated depends on the split axis.

use crate::config::SplitAxis;
use crate::workload::Gemm;

fn div_ceil(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// How the problem is split across clusters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Clustering {
    pub(crate) clusters: usize,
    pub(crate) split: SplitAxis,
}

impl Clustering {
    pub(crate) fn new(clusters: usize, split: SplitAxis) -> Self {
        Self {
            clusters: clusters.max(1),
            split,
        }
    }

    /// The sub-problem one cluster works on.
    pub(crate) fn sub_gemm(&self, g: Gemm) -> Gemm {
        let p = self.clusters;
        match self.split {
            SplitAxis::M => Gemm::new(div_ceil(g.m, p), g.n, g.k),
            SplitAxis::N => Gemm::new(g.m, div_ceil(g.n, p), g.k),
            SplitAxis::K => Gemm::new(g.m, g.n, div_ceil(g.k, p)),
        }
    }

    /// Replication factors `(activations, weights)` of the aggregate traffic.
    ///
    /// Splitting `M` partitions the activations but every cluster needs the
    /// whole weight tile; splitting `N` is the other way round; splitting `K`
    /// partitions both and only needs a final reduction.
    pub(crate) fn replication(&self) -> (usize, usize) {
        match self.split {
            SplitAxis::M => (1, self.clusters),
            SplitAxis::N => (self.clusters, 1),
            SplitAxis::K => (1, 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_gemm_by_axis() {
        let g = Gemm::new(128, 2048, 2048);
        assert_eq!(
            Clustering::new(4, SplitAxis::M).sub_gemm(g),
            Gemm::new(32, 2048, 2048)
        );
        assert_eq!(
            Clustering::new(4, SplitAxis::N).sub_gemm(g),
            Gemm::new(128, 512, 2048)
        );
        assert_eq!(
            Clustering::new(4, SplitAxis::K).sub_gemm(g),
            Gemm::new(128, 2048, 512)
        );
    }

    #[test]
    fn replication_follows_the_split_axis() {
        assert_eq!(Clustering::new(8, SplitAxis::M).replication(), (1, 8));
        assert_eq!(Clustering::new(8, SplitAxis::N).replication(), (8, 1));
        assert_eq!(Clustering::new(8, SplitAxis::K).replication(), (1, 1));
    }

    #[test]
    fn single_cluster_is_the_original_problem() {
        let g = Gemm::new(64, 96, 32);
        assert_eq!(Clustering::new(1, SplitAxis::N).sub_gemm(g), g);
        assert_eq!(Clustering::new(1, SplitAxis::M).replication(), (1, 1));
    }
}
