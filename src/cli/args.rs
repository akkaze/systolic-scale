//! Command-line argument definitions.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::config::{ArchPreset, ScaleIni, SimConfig};

pub(crate) const DEFAULT_DRAM: &str = "configs/ddr4_2400.yaml";

#[derive(Parser)]
#[command(
    name = "systolic-scale",
    version,
    about = "Systolic-array accelerator simulator with a cycle-accurate DRAM backend"
)]
pub struct Cli {
    #[command(subcommand)]
    pub(crate) cmd: Cmd,
}

#[derive(Subcommand)]
pub(crate) enum Cmd {
    /// Simulate a dense GEMM (C[M,N] += A[M,K] * B[K,N]).
    Gemm {
        #[command(flatten)]
        common: Common,
        /// Output rows (M). For decode templates this is the token count and
        /// defaults to the preset's value (e.g. 4 for `llm-mtp-decode`).
        #[arg(long)]
        m: Option<usize>,
        /// Output columns (N).
        #[arg(long)]
        n: usize,
        /// Reduction depth (K).
        #[arg(long)]
        k: usize,
    },
    /// Simulate a 2-D convolution, lowered to GEMM via im2col.
    Conv {
        #[command(flatten)]
        common: Common,
        /// Input height.
        #[arg(long)]
        h: usize,
        /// Input width.
        #[arg(long)]
        w: usize,
        /// Input channels.
        #[arg(long)]
        c: usize,
        /// Output channels.
        #[arg(long)]
        k: usize,
        /// Kernel height.
        #[arg(long, default_value_t = 3)]
        r: usize,
        /// Kernel width.
        #[arg(long, default_value_t = 3)]
        s: usize,
        #[arg(long, default_value_t = 1)]
        stride: usize,
        #[arg(long, default_value_t = 0)]
        padding: usize,
    },
    /// Simulate a multi-layer topology file (CSV: name, M, N, K per row).
    Topology {
        #[command(flatten)]
        common: Common,
        /// Topology CSV file.
        #[arg(long)]
        file: PathBuf,
    },
    /// List the built-in architecture templates.
    Presets,
}

#[derive(Args)]
pub(crate) struct Common {
    /// Architecture template (see `presets`). Every field below overrides it.
    #[arg(long, conflicts_with = "scale_config")]
    preset: Option<String>,
    /// `.cfg` (INI) file to use as the base configuration.
    #[arg(long, conflicts_with = "preset")]
    scale_config: Option<PathBuf>,
    /// Ramulator 2.1 YAML configuration.
    #[arg(long)]
    dram: Option<PathBuf>,
    #[arg(long)]
    height: Option<usize>,
    #[arg(long)]
    width: Option<usize>,
    /// Dataflow: ws | os | is | ws-os | as-os | rs | ws-is.
    #[arg(long)]
    dataflow: Option<String>,
    /// On-chip buffer size in KiB.
    #[arg(long)]
    sram_kb: Option<usize>,
    /// Bytes per element.
    #[arg(long)]
    elem_bytes: Option<usize>,
    /// Sustained bus bandwidth in bytes per DRAM cycle.
    #[arg(long)]
    bytes_per_cycle: Option<f64>,
    /// Disable overlapping the next tile's fetch with the current compute.
    #[arg(long)]
    no_double_buffer: bool,
    /// Emit JSON instead of a human-readable report.
    #[arg(long)]
    json: bool,
}

impl Common {
    /// Token count (that is, `M`) declared by the selected preset, if any.
    pub(crate) fn preset_tokens(&self) -> Option<usize> {
        self.preset
            .as_deref()
            .and_then(ArchPreset::get)
            .and_then(|p| p.tokens)
    }

    /// Resolve the base configuration (template / SCALE cfg / defaults) and
    /// apply explicit overrides.
    pub(crate) fn into_config(self) -> Result<(SimConfig, bool), String> {
        let dram = self.dram.unwrap_or_else(|| PathBuf::from(DEFAULT_DRAM));
        let mut cfg = if let Some(path) = &self.scale_config {
            ScaleIni::from_file(path)?.to_config(dram)
        } else {
            match &self.preset {
                Some(name) => {
                    let t = ArchPreset::get(name).ok_or_else(|| {
                        format!(
                            "unknown preset `{name}` (available: {})",
                            ArchPreset::names()
                        )
                    })?;
                    t.to_config(dram)
                }
                None => {
                    let mut c = SimConfig::default();
                    c.memory.dram_config = dram;
                    c
                }
            }
        };

        if let Some(h) = self.height {
            cfg.array.height = h;
        }
        if let Some(w) = self.width {
            cfg.array.width = w;
        }
        if let Some(df) = &self.dataflow {
            cfg.array.dataflow = df.parse()?;
        }
        if let Some(s) = self.sram_kb {
            cfg.memory.sram_kb = s;
        }
        if let Some(e) = self.elem_bytes {
            cfg.memory.elem_bytes = e;
        }
        if let Some(b) = self.bytes_per_cycle {
            cfg.memory.bytes_per_cycle = b;
        }
        cfg.double_buffer = !self.no_double_buffer;

        Ok((cfg, self.json))
    }
}
