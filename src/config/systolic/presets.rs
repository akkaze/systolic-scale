//! Parameterised architecture templates.

use std::path::PathBuf;

use crate::config::{ArrayConfig, Datapath, Implementation, MemoryConfig, SimConfig};

use super::Dataflow;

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
    pub datapath: Datapath,
    pub bytes_per_cycle: f64,
    /// Default number of tokens per decode step (that is, `M`), used when the
    /// CLI does not pass `--m`. Only decode-oriented templates set this.
    pub tokens: Option<usize>,
}

impl ArchPreset {
    /// Turn the template into a runnable config.
    pub fn to_config(&self, dram_config: impl Into<PathBuf>) -> SimConfig {
        SimConfig {
            implementation: Implementation::Systolic(ArrayConfig {
                height: self.height,
                width: self.width,
                dataflow: self.dataflow,
                ..ArrayConfig::default()
            }),
            memory: MemoryConfig {
                dram_config: dram_config.into(),
                sram_kb: self.sram_kb,
                datapath: self.datapath,
                bytes_per_cycle: self.bytes_per_cycle,
                mem_clock_ratio: 1,
                ..MemoryConfig::default()
            },
            double_buffer: true,
            stream_writeback: false,
        }
    }
}

/// Built-in architecture templates.
pub const PRESETS: &[ArchPreset] = &[
    ArchPreset {
        name: "scale-ws",
        description: "weight-stationary array, fp32, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::WS,
        sram_kb: 256,
        datapath: Datapath::Fp32,
        bytes_per_cycle: 64.0,
        tokens: None,
    },
    ArchPreset {
        name: "scale-os",
        description: "output-stationary array, fp32, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::OS,
        sram_kb: 256,
        datapath: Datapath::Fp32,
        bytes_per_cycle: 64.0,
        tokens: None,
    },
    ArchPreset {
        name: "scale-is",
        description: "input-stationary array, fp32, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::IS,
        sram_kb: 256,
        datapath: Datapath::Fp32,
        bytes_per_cycle: 64.0,
        tokens: None,
    },
    ArchPreset {
        name: "llm-decode",
        description: "LLM decode (GEMV-like) hybrid AS-OS array, fp16, 32x16",
        height: 32,
        width: 16,
        dataflow: Dataflow::AS_OS,
        sram_kb: 512,
        datapath: Datapath::Fp16,
        bytes_per_cycle: 128.0,
        tokens: None,
    },
    ArchPreset {
        name: "llm-mtp-decode",
        description: "LLM multi-token-prediction decode, AS-OS, fp16, 32x32, 4 tokens/step",
        height: 32,
        width: 32,
        dataflow: Dataflow::AS_OS,
        sram_kb: 1024,
        datapath: Datapath::Fp16,
        bytes_per_cycle: 256.0,
        tokens: Some(4),
    },
    ArchPreset {
        name: "llm-prefill",
        description: "LLM prefill (large-M GEMM) weight-stationary array, fp16, 32x32",
        height: 32,
        width: 32,
        dataflow: Dataflow::WS,
        sram_kb: 1024,
        datapath: Datapath::Fp16,
        bytes_per_cycle: 256.0,
        tokens: None,
    },
    ArchPreset {
        name: "eyeriss-rs",
        description: "Eyeriss-style row-stationary array, fp16, 12x14",
        height: 12,
        width: 14,
        dataflow: Dataflow::RS,
        sram_kb: 108,
        datapath: Datapath::Fp16,
        bytes_per_cycle: 64.0,
        tokens: None,
    },
    ArchPreset {
        name: "dual-stationary",
        description: "Weight + activation stationary array (compute-bound reference), fp16, 16x16",
        height: 16,
        width: 16,
        dataflow: Dataflow::WS_IS,
        sram_kb: 256,
        datapath: Datapath::Fp16,
        bytes_per_cycle: 128.0,
        tokens: None,
    },
];

impl ArchPreset {
    /// Look up a template by name (case-insensitive).
    pub fn get(name: &str) -> Option<&'static ArchPreset> {
        PRESETS.iter().find(|p| p.name.eq_ignore_ascii_case(name))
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
    fn presets_are_unique_and_resolvable() {
        for p in PRESETS {
            assert!(ArchPreset::get(p.name).is_some());
        }
        assert!(ArchPreset::get("llm-decode").unwrap().dataflow == Dataflow::AS_OS);
    }

    #[test]
    fn mtp_decode_defaults_to_four_tokens() {
        let p = ArchPreset::get("llm-mtp-decode").unwrap();
        assert_eq!(p.dataflow, Dataflow::AS_OS);
        assert_eq!((p.height, p.width), (32, 32));
        assert_eq!(p.tokens, Some(4));
        // Non-decode templates do not preset a token count.
        assert_eq!(ArchPreset::get("llm-prefill").unwrap().tokens, None);
    }
}
