//! Broadcast outer-product detail: issue slots, fixed latency and the two
//! orthogonal broadcast networks.

use serde::{Deserialize, Serialize};

/// Broadcast outer-product detail: issue slots, fixed latency and the two
/// orthogonal broadcast networks. Fan-out and bus widths are derived, never
/// hard-coded to the default 32×32 shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OuterProductStats {
    pub rows: usize,
    pub cols: usize,
    pub pipe_regs: usize,
    pub row_tiles: usize,
    pub col_tiles: usize,
    pub issue_cycles: u64,
    pub activation_fanout: usize,
    pub weight_fanout: usize,
    pub activation_bus_bits: usize,
    pub weight_bus_bits: usize,
    pub operand_bytes: u64,
    pub result_bytes: u64,
}
