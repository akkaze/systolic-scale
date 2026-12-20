//! Configuration types: array geometry, memory hierarchy and the full
//! simulator configuration.
//!
//! Dataflows live in [`dataflow`], architecture templates in [`presets`], and
//! SCALE-Sim `.cfg` parsing in [`scale_ini`].

pub mod dataflow;
pub mod presets;
pub mod scale_ini;

use std::path::PathBuf;

pub use dataflow::Dataflow;
pub use presets::{ArchPreset, PRESETS};
pub use scale_ini::ScaleIni;

/// Geometry of the systolic array.
#[derive(Debug, Clone)]
pub struct ArrayConfig {
    /// Rows of MACs.
    pub height: usize,
    /// Columns of MACs.
    pub width: usize,
    pub dataflow: Dataflow,
}

impl Default for ArrayConfig {
    fn default() -> Self {
        Self {
            height: 16,
            width: 16,
            dataflow: Dataflow::Ws,
        }
    }
}

/// Memory hierarchy configuration.
#[derive(Debug, Clone)]
pub struct MemoryConfig {
    /// Path to a Ramulator 2.1 YAML config (External frontend).
    pub dram_config: PathBuf,
    /// On-chip buffer capacity in KiB.
    pub sram_kb: usize,
    /// Bytes per element (2 = fp16, 4 = fp32, ...).
    pub elem_bytes: usize,
    /// Sustained bus bandwidth in bytes per DRAM cycle.
    pub bytes_per_cycle: f64,
    /// DRAM cycles per array cycle (1 = same clock).
    pub mem_clock_ratio: u64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            dram_config: PathBuf::from("configs/ddr4_2400.yaml"),
            sram_kb: 256,
            elem_bytes: 4,
            bytes_per_cycle: 64.0,
            mem_clock_ratio: 1,
        }
    }
}

/// Full simulator configuration.
#[derive(Debug, Clone, Default)]
pub struct SimConfig {
    pub array: ArrayConfig,
    pub memory: MemoryConfig,
    /// Overlap the next tile's DRAM fetch with the current tile's compute.
    pub double_buffer: bool,
}

impl SimConfig {
    pub fn new(array: ArrayConfig, memory: MemoryConfig) -> Self {
        Self {
            array,
            memory,
            double_buffer: true,
        }
    }
}
