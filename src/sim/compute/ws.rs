//! Weight-stationary: weights stay in the array only within one output tile.

use super::{AccMode, Compute, Dims};
use crate::config::ArrayConfig;

pub(crate) struct Ws;

impl Compute for Ws {
    fn acc_modes(&self) -> (AccMode, AccMode) {
        // Activations are cached; weights are re-streamed per output tile.
        (AccMode::Cached, AccMode::Streamed)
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
        (array.height * elem_bytes) as u64
    }

    fn output_stationary(&self) -> bool {
        false
    }
}
