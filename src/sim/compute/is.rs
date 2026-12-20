//! Input-stationary: activations stay in the array across the N loop.

use super::{AccMode, Compute, Dims};
use crate::config::ArrayConfig;

pub(crate) struct Is;

impl Compute for Is {
    fn acc_modes(&self) -> (AccMode, AccMode) {
        // Activations pinned in the array; weights cached in the buffer.
        (AccMode::Pinned, AccMode::Cached)
    }

    fn order(&self, d: Dims) -> Vec<(usize, usize, usize)> {
        let mut v = Vec::with_capacity(d.m_tiles * d.n_tiles * d.k_tiles);
        for kt in 0..d.k_tiles {
            for mi in 0..d.m_tiles {
                for ni in 0..d.n_tiles {
                    v.push((mi, ni, kt));
                }
            }
        }
        v
    }

    fn per_k_bytes(&self, array: &ArrayConfig, elem_bytes: usize) -> u64 {
        (array.width * elem_bytes) as u64
    }

    fn output_stationary(&self) -> bool {
        false
    }
}
