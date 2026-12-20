//! Configuration types and architecture templates.
//!
//! Every architecture is described by a fully parameterised [`ArchPreset`]:
//! array geometry, dataflow, on-chip buffer size, element width and bus
//! bandwidth. Presets are just defaults — any field can be overridden from the
//! CLI or by constructing [`SimConfig`] directly.

use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Dataflow of the MAC array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dataflow {
    /// Weights stay in the array; activations stream through it.
    Ws,
    /// Partial sums stay in the array; weights/activations stream.
    Os,
    /// Activations stay in the array; weights stream.
    Is,
    /// Hybrid weight-stationary + output-stationary: weights are held in the
    /// PEs across the output-row loop, partial sums accumulate in place.
    /// This is the natural mapping for LLM **decode** (GEMV-like, `M` small,
    /// `K`/`N` large), where re-reading weights dominates cost.
    WsOs,
}

impl Dataflow {
    pub fn as_str(self) -> &'static str {
        match self {
            Dataflow::Ws => "ws",
            Dataflow::Os => "os",
            Dataflow::Is => "is",
            Dataflow::WsOs => "ws-os",
        }
    }

    /// Whether weights are pinned in the array (loaded once per K/N tile).
    pub fn weights_stationary(self) -> bool {
        matches!(self, Dataflow::Ws | Dataflow::WsOs)
    }

    /// Whether partial sums stay in the array across K blocks.
    pub fn output_stationary(self) -> bool {
        matches!(self, Dataflow::Os | Dataflow::WsOs)
    }
}

impl FromStr for Dataflow {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "ws" | "weight" | "weight-stationary" => Ok(Dataflow::Ws),
            "os" | "output" | "output-stationary" => Ok(Dataflow::Os),
            "is" | "input" | "input-stationary" => Ok(Dataflow::Is),
            "ws-os" | "wsos" | "hybrid" | "ws+os" => Ok(Dataflow::WsOs),
            other => Err(format!(
                "unknown dataflow `{other}` (use ws|os|is|ws-os)"
            )),
        }
    }
}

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

/// A parameterised architecture template.
///
/// Presets only supply defaults; every field is individually overridable, so a
/// template is a starting point rather than a fixed design.
#[derive(Debug, Clone, Copy)]
pub struct ArchPreset {
    /// Stable identifier used by `--preset`.
    pub name: &'static str,
    /// One-line description.
    pub description: &'static str,
    pub height: usize,
    pub width: usize,
    pub dataflow: Dataflow,
    pub sram_kb: usize,
    pub elem_bytes: usize,
    pub bytes_per_cycle: f64,
}

impl ArchPreset {
    /// Turn the template into a runnable config.
    pub fn to_config(&self, dram_config: impl Into<PathBuf>) -> SimConfig {
        SimConfig {
            array: ArrayConfig {
                height: self.height,
                width: self.width,
                dataflow: self.dataflow,
            },
            memory: MemoryConfig {
                dram_config: dram_config.into(),
                sram_kb: self.sram_kb,
                elem_bytes: self.elem_bytes,
                bytes_per_cycle: self.bytes_per_cycle,
                mem_clock_ratio: 1,
            },
            double_buffer: true,
        }
    }
}

/// Built-in architecture templates.
pub const PRESETS: &[ArchPreset] = &[
    ArchPreset {
        name: "scale-ws",
        description: "SCALE-Sim style weight-stationary array, fp32, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::Ws,
        sram_kb: 256,
        elem_bytes: 4,
        bytes_per_cycle: 64.0,
    },
    ArchPreset {
        name: "scale-os",
        description: "SCALE-Sim style output-stationary array, fp32, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::Os,
        sram_kb: 256,
        elem_bytes: 4,
        bytes_per_cycle: 64.0,
    },
    ArchPreset {
        name: "scale-is",
        description: "SCALE-Sim style input-stationary array, fp32, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::Is,
        sram_kb: 256,
        elem_bytes: 4,
        bytes_per_cycle: 64.0,
    },
    ArchPreset {
        name: "llm-decode",
        description: "LLM decode (GEMV-like) hybrid WS-OS array, fp16, 32x16",
        height: 32,
        width: 16,
        dataflow: Dataflow::WsOs,
        sram_kb: 512,
        elem_bytes: 2,
        bytes_per_cycle: 128.0,
    },
    ArchPreset {
        name: "llm-prefill",
        description: "LLM prefill (large-M GEMM) weight-stationary array, fp16, 32x32",
        height: 32,
        width: 32,
        dataflow: Dataflow::Ws,
        sram_kb: 1024,
        elem_bytes: 2,
        bytes_per_cycle: 256.0,
    },
];

impl ArchPreset {
    /// Look up a template by name (case-insensitive).
    pub fn get(name: &str) -> Option<&'static ArchPreset> {
        PRESETS
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// Comma-separated list of template names.
    pub fn names() -> String {
        PRESETS
            .iter()
            .map(|p| p.name)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hybrid_dataflow() {
        assert_eq!("ws-os".parse::<Dataflow>().unwrap(), Dataflow::WsOs);
        assert_eq!("hybrid".parse::<Dataflow>().unwrap(), Dataflow::WsOs);
        assert_eq!("WSOS".parse::<Dataflow>().unwrap(), Dataflow::WsOs);
        assert_eq!(Dataflow::WsOs.as_str(), "ws-os");
    }

    #[test]
    fn hybrid_stationarity_flags() {
        assert!(Dataflow::WsOs.weights_stationary());
        assert!(Dataflow::WsOs.output_stationary());
        assert!(!Dataflow::Ws.output_stationary());
        assert!(!Dataflow::Is.weights_stationary());
    }

    #[test]
    fn presets_are_unique_and_resolvable() {
        for p in PRESETS {
            assert!(ArchPreset::get(p.name).is_some());
        }
        assert!(ArchPreset::get("llm-decode").unwrap().dataflow == Dataflow::WsOs);
    }
}
