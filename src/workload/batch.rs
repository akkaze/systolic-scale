//! Batched GEMV: one GEMM shape executed `batches` times.
//!
//! Two workloads share this description. A **token batch** (prefill chunk, MTP)
//! pushes `B` activations through one weight tile, so the weights stay put
//! between batches. A **grouped** GEMM (MoE experts, LoRA adapters) gives every
//! batch its own weight tile, so each batch starts on cold weights. The flag is
//! what separates the two: only the second case needs per-batch weight
//! addresses.

use super::Gemm;

/// `B` repetitions of one GEMM shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedGemm {
    /// How many times the GEMM runs.
    pub batches: usize,
    /// Shape of one batch.
    pub gemm: Gemm,
    /// One weight tile shared by every batch (`true`), or one per batch.
    pub share_weights: bool,
}

impl BatchedGemm {
    pub fn new(batches: usize, gemm: Gemm, share_weights: bool) -> Self {
        Self {
            batches,
            gemm,
            share_weights,
        }
    }

    /// Multiply-accumulate operations over all batches.
    pub fn macs(&self) -> u64 {
        self.batches as u64 * self.gemm.macs()
    }

    /// Arithmetic operations over all batches.
    pub fn ops(&self) -> u64 {
        2 * self.macs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_counts_scale_with_batches() {
        let b = BatchedGemm::new(4, Gemm::new(1, 8, 16), true);
        assert_eq!(b.macs(), 4 * 1 * 8 * 16);
        assert_eq!(b.ops(), 2 * b.macs());
    }
}
