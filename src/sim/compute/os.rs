//! Output-stationary: everything streams, the accumulator stays on chip.

use super::{AccMode, Compute, Dims};
use crate::config::ArrayConfig;

pub(crate) struct Os;

impl Compute for Os {
    fn acc_modes(&self) -> (AccMode, AccMode) {
        (AccMode::Streamed, AccMode::Streamed)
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

    fn accumulator_bytes(&self, array: &ArrayConfig, elem_bytes: usize) -> u64 {
        (array.height * array.width * elem_bytes) as u64
    }
}
