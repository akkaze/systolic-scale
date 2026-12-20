//! Row-stationary (Eyeriss style): rows of both operands stay on chip and
//! partial sums remain in the PEs.

use super::{AccMode, Compute, Dims};
use crate::config::ArrayConfig;

pub(crate) struct Rs;

impl Compute for Rs {
    fn acc_modes(&self) -> (AccMode, AccMode) {
        // Both operands are cached; the accumulator stays in the array.
        (AccMode::Cached, AccMode::Cached)
    }

    fn order(&self, d: Dims) -> Vec<(usize, usize, usize)> {
        let mut v = Vec::with_capacity(d.m_tiles * d.n_tiles * d.k_tiles);
        for kt in 0..d.k_tiles {
            for ni in 0..d.n_tiles {
                for mi in 0..d.m_tiles {
                    v.push((mi, ni, kt));
                }
            }
        }
        v
    }

    fn per_k_bytes(&self, array: &ArrayConfig, elem_bytes: usize) -> u64 {
        ((array.height + array.width) * elem_bytes) as u64
    }

    fn output_stationary(&self) -> bool {
        true
    }
}
