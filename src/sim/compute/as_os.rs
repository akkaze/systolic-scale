//! Activation-stationary + output-stationary hybrid (LLM decode).
//!
//! The (small) activation tile stays in the array across the N loop while
//! weights stream through it; partial sums accumulate in place so K blocking
//! never needs a partial-sum round trip.

use super::{AccMode, Compute, Dims};
use crate::config::ArrayConfig;

pub(crate) struct AsOs;

impl Compute for AsOs {
    fn acc_modes(&self) -> (AccMode, AccMode) {
        (AccMode::Pinned, AccMode::Streamed)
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
        (array.width * elem_bytes) as u64
    }

    fn output_stationary(&self) -> bool {
        true
    }
}
