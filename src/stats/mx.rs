//! MX tensor-core detail of a run: the tile loop and what it streams.

use serde::{Deserialize, Serialize};

/// MX tensor-core detail of a run: the tile loop and what it streams.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MxStats {
    pub vector_size: usize,
    pub npe: usize,
    pub reuse: usize,
    pub pipe_regs: usize,
    /// MX operand format, e.g. `fp8-e5m2`.
    pub format: String,
    /// Elements sharing one `E8M0` scale; zero when the format has none.
    pub block_size: usize,
    /// Whether the result is written in the operand format instead of the
    /// accumulator's.
    pub quantize: bool,
    pub row_tiles: usize,
    pub col_tiles: usize,
    /// Transport beats the whole GEMM retires.
    pub iterations: u64,
    /// Scratchpad cycles the operand and result streams need.
    pub stream_cycles: u64,
    pub operand_bytes: u64,
    pub result_bytes: u64,
}
