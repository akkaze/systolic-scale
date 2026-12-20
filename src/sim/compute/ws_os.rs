//! Weight-stationary + output-stationary hybrid (batched decode).
//!
//! Weights are pinned in the PEs for the whole M loop and partial sums
//! accumulate in place, removing per-K-block partial-sum write-back.

use super::{AccMode, Compute, Dims};
use crate::config::ArrayConfig;

pub(crate) struct WsOs;

impl Compute for WsOs {
    fn acc_modes(&self) -> (AccMode, AccMode) {
        (AccMode::Cached, AccMode::Pinned)
    }

    fn order(&self, d: Dims) -> Vec<(usize, usize, usize)> {
        let mut v = Vec::with_capacity(d.m_tiles * d.n_tiles * d.k_tiles);
        for ni in 0..d.n_tiles {
            for kt in 0..d.k_tiles {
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
        true
    }
}
