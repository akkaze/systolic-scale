//! Per-dataflow scheduling policies.
//!
//! Each dataflow lives in its own module and implements the [`Compute`] trait:
//! operand residency, loop order, K-block sizing and whether partial sums stay
//! on chip.

mod as_os;
mod is;
mod os;
mod rs;
mod ws;
mod ws_is;
mod ws_os;

use crate::config::{ArrayConfig, Dataflow};

/// How an operand tile reaches the array.
#[derive(Clone, Copy)]
pub(crate) enum AccMode {
    /// Held inside the array across an outer loop.
    Pinned,
    /// Cached in the on-chip buffer with LRU replacement.
    Cached,
    /// Re-read from DRAM for every tile.
    Streamed,
}

/// Tile counts of the blocked problem.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dims {
    pub m_tiles: usize,
    pub n_tiles: usize,
    pub k_tiles: usize,
}

/// Scheduling policy for one dataflow.
pub(crate) trait Compute: Sync {
    /// Residency of the `(A, B)` operands.
    fn acc_modes(&self) -> (AccMode, AccMode);

    /// Emission order of `(m_tile, n_tile, k_tile)`.
    fn order(&self, dims: Dims) -> Vec<(usize, usize, usize)>;

    /// Bytes of the cached operand(s) consumed per K step, used to size K
    /// blocks against the on-chip buffer.
    fn per_k_bytes(&self, array: &ArrayConfig, elem_bytes: usize) -> u64;

    /// Whether partial sums stay in the array across K blocks.
    fn output_stationary(&self) -> bool;

    /// Bytes held by the accumulator tile, if any.
    fn accumulator_bytes(&self, _array: &ArrayConfig, _elem_bytes: usize) -> u64 {
        0
    }
}

/// Resolve the policy for a dataflow.
pub(crate) fn for_dataflow(df: Dataflow) -> &'static dyn Compute {
    match df {
        Dataflow::Ws => &ws::Ws,
        Dataflow::Os => &os::Os,
        Dataflow::Is => &is::Is,
        Dataflow::WsOs => &ws_os::WsOs,
        Dataflow::AsOs => &as_os::AsOs,
        Dataflow::Rs => &rs::Rs,
        Dataflow::WsIs => &ws_is::WsIs,
    }
}
