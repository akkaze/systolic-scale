//! Parameterised broadcast outer-product templates.

use std::path::PathBuf;

use crate::config::{Datapath, Implementation, MemoryConfig, SimConfig};

use super::OuterProductConfig;

/// A parameterised broadcast outer-product template.
#[derive(Debug, Clone, Copy)]
pub struct OuterPreset {
    pub name: &'static str,
    pub description: &'static str,
    pub outer: OuterProductConfig,
    pub sram_kb: usize,
    pub datapath: Datapath,
    pub bytes_per_cycle: f64,
}

impl OuterPreset {
    pub fn to_config(&self, dram_config: impl Into<PathBuf>) -> SimConfig {
        SimConfig {
            implementation: Implementation::OuterProduct(self.outer),
            memory: MemoryConfig {
                dram_config: dram_config.into(),
                sram_kb: self.sram_kb,
                datapath: self.datapath,
                bytes_per_cycle: self.bytes_per_cycle,
                ..MemoryConfig::default()
            },
            double_buffer: true,
            stream_writeback: false,
        }
    }
}

/// The default 32×32 shape is a preset, not a fixed property of the engine.
/// Override it with `--height` / `--width`; add `--pipe-regs` for a pipelined
/// multiplier/accumulator instead of the ideal same-cycle result.
pub const OUTER_PRESETS: &[OuterPreset] = &[OuterPreset {
    name: "outer-32x32",
    description: "broadcast outer product, 32x32 int8 PEs, same-cycle result",
    outer: OuterProductConfig {
        rows: 32,
        cols: 32,
        pipe_regs: 0,
    },
    sram_kb: 256,
    datapath: Datapath::Int8,
    bytes_per_cycle: 64.0,
}];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_preset_is_a_32x32_same_cycle_engine() {
        assert_eq!(OUTER_PRESETS[0].outer.rows, 32);
        assert_eq!(OUTER_PRESETS[0].outer.cols, 32);
        assert_eq!(OUTER_PRESETS[0].outer.pipe_regs, 0);
    }
}
