//! Broadcast outer-product matrix-engine parameters.
//!
//! Every cycle one activation vector and one weight vector are broadcast across
//! an `rows × cols` array. Each PE multiplies the pair it receives and updates
//! its own accumulator, so there is no systolic wavefront and no per-tile fill
//! or drain. With a 32×32 array one activation value feeds the 32 MACs of its
//! row and one weight feeds the 32 MACs of its column in the same cycle: row and
//! column spatial reuse, with fan-out equal to the other dimension rather than
//! reuse held across cycles. `pipe_regs` is the fixed MAC latency; zero means a
//! combinational, same-cycle result, while a pipelined implementation pays the
//! latency once after the final issue.

pub mod presets;

use serde::{Deserialize, Serialize};

use crate::config::ElemWidth;

pub use presets::{OuterPreset, OUTER_PRESETS};

/// A broadcast outer-product engine with one output-stationary PE per tile
/// element. The default 32×32 shape is only a default, never a hardware
/// constant: both dimensions are independent parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OuterProductConfig {
    /// Output tile rows, and the number of activation elements broadcast per
    /// cycle. Each activation fans out to `cols` PEs.
    pub rows: usize,
    /// Output tile columns, and the number of weight elements broadcast per
    /// cycle. Each weight fans out to `rows` PEs.
    pub cols: usize,
    /// Fixed cycles from issuing an outer product to its result. Zero models a
    /// same-cycle combinational result; a pipelined MAC uses its actual depth.
    pub pipe_regs: usize,
}

impl Default for OuterProductConfig {
    fn default() -> Self {
        Self {
            rows: 32,
            cols: 32,
            pipe_regs: 0,
        }
    }
}

impl OuterProductConfig {
    /// One MAC per PE per issued outer product.
    pub fn peak_macs_per_cycle(&self) -> usize {
        self.rows * self.cols
    }

    pub fn row_tiles(&self, m: usize) -> usize {
        div_ceil(m, self.rows)
    }

    pub fn col_tiles(&self, n: usize) -> usize {
        div_ceil(n, self.cols)
    }

    /// Total issue slots: every output tile walks the full reduction axis once.
    pub fn issue_cycles(&self, m: usize, n: usize, k: usize) -> u64 {
        (self.row_tiles(m) * self.col_tiles(n)) as u64 * k as u64
    }

    /// Zero-based cycle index of the final result.
    ///
    /// All tiles can issue back to back. There is no array fill/drain term per
    /// tile; only the final issued operation waits for the fixed MAC pipeline.
    pub fn compute_cycles(&self, m: usize, n: usize, k: usize) -> u64 {
        let issues = self.issue_cycles(m, n, k);
        if issues == 0 {
            0
        } else {
            issues - 1 + self.pipe_regs as u64
        }
    }

    /// Fan-out of one activation on a row broadcast bus.
    pub fn activation_fanout(&self) -> usize {
        self.cols
    }

    /// Fan-out of one weight on a column broadcast bus.
    pub fn weight_fanout(&self) -> usize {
        self.rows
    }

    /// Source-side bus widths before fan-out, derived from the tile geometry
    /// and the independently configured operand precisions.
    pub fn activation_bus_bits(&self, act_bits: u32) -> usize {
        self.rows * act_bits as usize
    }

    pub fn weight_bus_bits(&self, weight_bits: u32) -> usize {
        self.cols * weight_bits as usize
    }

    /// Padded A and B bytes fetched for one output tile.
    pub fn tile_operand_bytes(&self, k: usize, act: ElemWidth, weight: ElemWidth) -> u64 {
        act.bytes(self.rows as u64 * k as u64) + weight.bytes(k as u64 * self.cols as u64)
    }

    /// Padded accumulator bytes written for one output tile.
    pub fn tile_result_bytes(&self, result: ElemWidth) -> u64 {
        result.bytes(self.rows as u64 * self.cols as u64)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.rows == 0 || self.cols == 0 {
            return Err("outer product needs height and width >= 1".to_string());
        }
        Ok(())
    }

    pub fn label(&self) -> String {
        format!("{}x{} pipe{}", self.rows, self.cols, self.pipe_regs)
    }
}

fn div_ceil(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ElemType;

    #[test]
    fn issues_one_outer_product_per_cycle_without_tile_fill() {
        let outer = OuterProductConfig::default();
        // 4 x 4 output tiles, 128 reduction steps each.
        assert_eq!(outer.issue_cycles(128, 128, 128), 2048);
        assert_eq!(outer.compute_cycles(128, 128, 128), 2047);
        // A single same-cycle outer product finishes at cycle zero.
        assert_eq!(outer.compute_cycles(32, 32, 1), 0);
    }

    #[test]
    fn fixed_pipeline_latency_is_paid_once_not_per_tile() {
        let outer = OuterProductConfig {
            pipe_regs: 7,
            ..OuterProductConfig::default()
        };
        assert_eq!(outer.compute_cycles(32, 32, 1), 7);
        assert_eq!(outer.compute_cycles(128, 128, 128), 2047 + 7);
    }

    #[test]
    fn geometry_and_broadcasts_are_parameterised() {
        let outer = OuterProductConfig {
            rows: 16,
            cols: 64,
            pipe_regs: 3,
        };
        assert_eq!(outer.peak_macs_per_cycle(), 1024);
        assert_eq!(outer.row_tiles(33), 3);
        assert_eq!(outer.col_tiles(129), 3);
        assert_eq!(outer.activation_fanout(), 64);
        assert_eq!(outer.weight_fanout(), 16);
        assert_eq!(outer.activation_bus_bits(8), 128);
        assert_eq!(outer.weight_bus_bits(4), 256);
        assert_eq!(outer.issue_cycles(32, 128, 8), 32);
        assert_eq!(outer.compute_cycles(32, 128, 8), 34);
    }

    #[test]
    fn sub_byte_operands_round_up_to_whole_bytes() {
        let outer = OuterProductConfig {
            rows: 3,
            cols: 5,
            pipe_regs: 0,
        };
        let int4 = ElemWidth::plain(ElemType::Int4);
        let fp32 = ElemWidth::plain(ElemType::Fp32);
        // A: 3*7*4 = 84 bits -> 11 B; B: 7*5*4 = 140 bits -> 18 B.
        assert_eq!(outer.tile_operand_bytes(7, int4, int4), 29);
        assert_eq!(outer.tile_result_bytes(fp32), 60);
        assert!(OuterProductConfig { rows: 0, ..outer }.validate().is_err());
        assert!(OuterProductConfig { cols: 0, ..outer }.validate().is_err());
    }

    #[test]
    fn mx_operands_carry_their_block_scales() {
        let outer = OuterProductConfig::default();
        let fp4 = ElemWidth::of(ElemType::Fp4E2M1, 32);
        let fp32 = ElemWidth::plain(ElemType::Fp32);
        // 32 rows x 128 of FP4 = 2048 B of data + one scale per row per block;
        // B is the same, so the tile streams twice that.
        assert_eq!(outer.tile_operand_bytes(128, fp4, fp4), 2 * (2048 + 32 * 4));
        // The outer-product array accumulates in whatever the datapath says.
        assert_eq!(outer.tile_result_bytes(fp32), 32 * 32 * 4);
    }
}
