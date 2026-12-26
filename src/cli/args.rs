//! Command-line argument definitions.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::config::{
    ArchPreset, ArrayConfig, Datapath, Implementation, MxConfig, MxFormat, OuterProductConfig,
    Reduction, ScaleIni, SimConfig, MX_PRESETS, OUTER_PRESETS,
};

pub(crate) const DEFAULT_DRAM: &str = "configs/ddr4_2400.yaml";

#[derive(Parser)]
#[command(
    name = "tensorcore",
    version,
    about = "Matrix-multiplication accelerator simulator with a cycle-accurate DRAM backend"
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
        /// Batches of the same GEMM shape. Each batch pushes its own
        /// activations through the array; `--weights` decides whether they
        /// share one weight tile.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Where the weights come from: `shared` keeps one tile for every batch
        /// (a token batch), `per-batch` gives each batch its own (grouped GEMM,
        /// e.g. MoE experts).
        #[arg(long, default_value = "shared")]
        weights: String,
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
    /// DRAM channel count; overrides the YAML by replicating its controller
    /// list. 0 keeps the YAML as-is. Must be a power of two.
    #[arg(long)]
    dram_channels: Option<usize>,
    /// Override `channel_mapper.interleave_bits` (cache lines per channel).
    #[arg(long)]
    dram_interleave_bits: Option<usize>,
    /// Systolic array height / outer-product output-tile rows.
    #[arg(long)]
    height: Option<usize>,
    /// Systolic array width / outer-product output-tile columns.
    #[arg(long)]
    width: Option<usize>,
    /// Dataflow: a named one (ws | os | is | ws-os | as-os | rs | ws-is) or any
    /// `<skeleton>[+:]<operand>[,...]` combination, e.g. `is:ifmap,ofmap`.
    #[arg(long)]
    dataflow: Option<String>,
    /// On-chip buffer size in KiB.
    #[arg(long)]
    sram_kb: Option<usize>,
    /// On-chip SRAM logical channels (banks); 0 keeps the capacity-only model.
    #[arg(long)]
    sram_banks: Option<usize>,
    /// Bytes per bank word.
    #[arg(long)]
    sram_bank_width: Option<usize>,
    /// Ports per bank.
    #[arg(long)]
    sram_ports: Option<usize>,
    /// Address generation: contiguous | channel[:tau] | token[:tau] |
    /// skewed[:tau] for every operand, or `auto` to derive one layout per
    /// operand from the rule that the reduction axis stays contiguous inside a
    /// port band.
    #[arg(long)]
    layout: Option<String>,
    /// How requests reach the DRAM channels: `interleave` rotates cache lines
    /// over the controllers by their address bits, `layout` pins every layout
    /// group to one controller and needs no interleaving.
    #[arg(long)]
    dram_bind: Option<String>,
    /// Static slices per operand, e.g. `16` or `act:4,weight:16`. Each operand
    /// is cut into that many equal slices; the slice width is derived.
    #[arg(long)]
    lanes: Option<String>,
    /// Number of compute clusters working on the same GEMM.
    #[arg(long)]
    clusters: Option<usize>,
    /// Clusters split this axis: m | n | k.
    #[arg(long)]
    split: Option<String>,
    /// How a split-K run combines the partial sums: `dram` (round trip) or
    /// `tree[:<trees>[x<fanin>]]` (on chip, when the partials fit).
    #[arg(long)]
    reduction: Option<String>,
    /// Adder trees at the reduction boundary; they are shared by the partials
    /// that meet there, so this is not the cluster count. Default 1.
    #[arg(long)]
    adder_trees: Option<usize>,
    /// Inputs per adder tree (fan-in). Default 2.
    #[arg(long)]
    adder_fanin: Option<usize>,
    /// PE datapath / precision, e.g. fp32, fp16, fp16xint4, int8xint4, a
    /// microscaling format (fp8, fp8alt, fp6, fp6alt, fp4) or
    /// `act:weight:acc` for a custom mix (e.g. `fp4-e2m1:fp8-e5m2:fp32`).
    #[arg(long)]
    datapath: Option<String>,
    /// Sustained bus bandwidth in bytes per DRAM cycle.
    #[arg(long)]
    bytes_per_cycle: Option<f64>,
    /// Disable overlapping the next tile's fetch with the current compute.
    #[arg(long)]
    no_double_buffer: bool,
    /// Write each output cache line back to DRAM as soon as it is final,
    /// overlapping the write-back with the remaining compute.
    #[arg(long)]
    stream_writeback: bool,
    /// Implementation family: `systolic` (a MAC array with a dataflow),
    /// `mxcore` (a microscaling tensor core), or `outer` (a broadcast
    /// outer-product array). The family fixes which knobs below apply.
    #[arg(long = "impl", visible_alias = "implementation", value_name = "FAMILY")]
    implementation: Option<String>,
    /// MX dot-product depth, one MX block of elements.
    #[arg(long)]
    vector_size: Option<usize>,
    /// MX parallel dot-product units (also the output tile width).
    #[arg(long)]
    npe: Option<usize>,
    /// MX A-row reuse factor (also the output-buffer depth).
    #[arg(long)]
    reuse: Option<usize>,
    /// MX elastic-pipeline input stages, or an outer product's fixed MAC
    /// latency. Outer-product accepts zero for a same-cycle result.
    #[arg(long)]
    pipe_regs: Option<usize>,
    /// MX operand format: fp8 | fp8alt | fp6 | fp6alt | fp4. It is a datapath
    /// format, so any family can run it; the accumulator stays as configured.
    #[arg(long)]
    mx_format: Option<String>,
    /// Elements sharing one MX `E8M0` scale.
    #[arg(long)]
    block_size: Option<usize>,
    /// MX TCDM bus width in bits.
    #[arg(long)]
    tcdm_bits: Option<usize>,
    /// Keep the accumulator's format for `C` instead of re-quantizing it to the
    /// operand format.
    #[arg(long)]
    no_quantize: bool,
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
                    // Presets cover all families; an explicit --impl below can
                    // still replace the selected family's default configuration.
                    if let Some(t) = ArchPreset::get(name) {
                        t.to_config(dram)
                    } else if let Some(t) = MX_PRESETS.iter().find(|p| p.name == name) {
                        t.to_config(dram)
                    } else if let Some(t) = OUTER_PRESETS.iter().find(|p| p.name == name) {
                        t.to_config(dram)
                    } else {
                        return Err(format!(
                            "unknown preset `{name}` (available: {} | {} | {})",
                            ArchPreset::names(),
                            MX_PRESETS
                                .iter()
                                .map(|p| p.name)
                                .collect::<Vec<_>>()
                                .join(", "),
                            OUTER_PRESETS
                                .iter()
                                .map(|p| p.name)
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                }
                None => {
                    let mut c = SimConfig::default();
                    c.memory.dram_config = dram;
                    c
                }
            }
        };

        // Pick the family first: the flags below belong to one family each, so
        // applying them before the choice would silently drop them.
        if let Some(family) = &self.implementation {
            cfg.implementation = match family.trim().to_ascii_lowercase().as_str() {
                "systolic" | "array" | "mac" => match cfg.implementation {
                    Implementation::Systolic(a) => Implementation::Systolic(a),
                    _ => Implementation::Systolic(ArrayConfig::default()),
                },
                "mxcore" | "mx" | "microscaling" => match cfg.implementation {
                    Implementation::MxCore(m) => Implementation::MxCore(m),
                    _ => Implementation::MxCore(MxConfig::default()),
                },
                "outer" | "outer-product" | "broadcast" | "broadcast-outer" => {
                    match cfg.implementation {
                        Implementation::OuterProduct(o) => Implementation::OuterProduct(o),
                        _ => Implementation::OuterProduct(OuterProductConfig::default()),
                    }
                }
                other => {
                    return Err(format!(
                        "unknown implementation `{other}` (expected systolic | mxcore | outer)"
                    ))
                }
            };
        }

        // Geometry is shared by systolic and outer-product arrays. Other flags
        // remain family-specific; pipe-regs is shared only by MX and outer.
        let shape_flags = self.height.is_some() || self.width.is_some();
        let systolic_flags = self.dataflow.is_some()
            || self.clusters.is_some()
            || self.split.is_some()
            || self.reduction.is_some()
            || self.adder_trees.is_some()
            || self.adder_fanin.is_some();
        let mx_flags = self.vector_size.is_some()
            || self.npe.is_some()
            || self.reuse.is_some()
            || self.tcdm_bits.is_some();

        match &mut cfg.implementation {
            Implementation::Systolic(array) => {
                if mx_flags {
                    return Err(
                        "mxcore parameters need `--impl mxcore` (or an mxcore preset)".to_string(),
                    );
                }
                if self.pipe_regs.is_some() {
                    return Err(
                        "pipeline registers need `--impl mxcore` or `--impl outer`".to_string()
                    );
                }
                if let Some(h) = self.height {
                    array.height = h;
                }
                if let Some(w) = self.width {
                    array.width = w;
                }
                if let Some(df) = &self.dataflow {
                    array.dataflow = df.parse()?;
                }
                if let Some(c) = self.clusters {
                    array.clusters = c;
                }
                if let Some(s) = &self.split {
                    array.split = s.parse()?;
                }
            }
            Implementation::MxCore(mx) => {
                if systolic_flags || shape_flags {
                    return Err(
                        "systolic parameters need `--impl systolic` (the default)".to_string()
                    );
                }
                if let Some(v) = self.vector_size {
                    mx.vector_size = v;
                }
                if let Some(n) = self.npe {
                    mx.npe = n;
                }
                if let Some(r) = self.reuse {
                    mx.reuse = r;
                }
                if let Some(p) = self.pipe_regs {
                    mx.pipe_regs = p;
                }
                if let Some(b) = self.tcdm_bits {
                    mx.tcdm_bits = b;
                }
            }
            Implementation::OuterProduct(outer) => {
                if systolic_flags {
                    return Err(
                        "systolic parameters need `--impl systolic` (the default)".to_string()
                    );
                }
                if mx_flags {
                    return Err(
                        "mxcore parameters need `--impl mxcore` (or an mxcore preset)".to_string(),
                    );
                }
                if let Some(h) = self.height {
                    outer.rows = h;
                }
                if let Some(w) = self.width {
                    outer.cols = w;
                }
                if let Some(p) = self.pipe_regs {
                    outer.pipe_regs = p;
                }
            }
        }
        if let Some(n) = self.dram_channels {
            cfg.memory.dram_channels = n;
        }
        if let Some(b) = self.dram_interleave_bits {
            cfg.memory.dram_interleave_bits = Some(b);
        }
        if let Some(s) = self.sram_kb {
            cfg.memory.sram_kb = s;
        }
        if let Some(b) = self.sram_banks {
            cfg.memory.sram.banks = b;
        }
        if let Some(w) = self.sram_bank_width {
            cfg.memory.sram.bank_width_b = w;
        }
        if let Some(p) = self.sram_ports {
            cfg.memory.sram.ports = p;
        }
        if let Some(l) = &self.layout {
            cfg.memory.layout = l.parse()?;
        }
        if let Some(b) = &self.dram_bind {
            cfg.memory.dram_bind = b.parse()?;
        }
        if let Some(l) = &self.lanes {
            cfg.memory.lanes = l.parse()?;
        }
        if let Some(r) = &self.reduction {
            cfg.memory.reduction = r.parse()?;
        }
        if let Reduction::Tree { trees, fanin } = cfg.memory.reduction {
            // The merge unit belongs to the boundary, not to the clusters: its
            // shape is a hardware quantity of its own. Zeros mean "derive", so
            // the resolved configuration is what the report and the JSON carry.
            let trees = self.adder_trees.unwrap_or(trees).max(1);
            let fanin = self.adder_fanin.unwrap_or(fanin);
            if fanin == 1 {
                return Err("an adder tree needs fan-in >= 2".to_string());
            }
            cfg.memory.reduction = Reduction::Tree {
                trees,
                fanin: fanin.max(2),
            };
        }
        if let Some(d) = &self.datapath {
            cfg.memory.datapath = d.parse()?;
        }
        // `--mx-format` names the same thing as a datapath spelled with one MX
        // element format twice, so it only sets the two operands and leaves the
        // accumulator alone. It is not family-specific.
        if let Some(f) = &self.mx_format {
            let elem = f.parse::<MxFormat>()?.elem_type();
            cfg.memory.datapath = Datapath::Custom(elem, elem, cfg.memory.datapath.acc());
        }
        if let Some(b) = self.block_size {
            cfg.memory.block_size = b;
        }
        if self.no_quantize {
            cfg.memory.quantize_result = false;
        }
        if let Some(b) = self.bytes_per_cycle {
            cfg.memory.bytes_per_cycle = b;
        }
        cfg.double_buffer = !self.no_double_buffer;
        cfg.stream_writeback = self.stream_writeback;

        cfg.validate()?;
        Ok((cfg, self.json))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_config(args: &[&str]) -> Result<SimConfig, String> {
        let cli = Cli::try_parse_from(args).map_err(|e| e.to_string())?;
        match cli.cmd {
            Cmd::Gemm { common, .. } => common.into_config().map(|(cfg, _)| cfg),
            _ => Err("test expects a gemm command".to_string()),
        }
    }

    #[test]
    fn outer_product_geometry_and_latency_are_overridable() {
        let cfg = parse_config(&[
            "tensorcore",
            "gemm",
            "--impl",
            "outer",
            "--height",
            "16",
            "--width",
            "64",
            "--pipe-regs",
            "7",
            "--m",
            "32",
            "--n",
            "128",
            "--k",
            "8",
        ])
        .unwrap();
        match cfg.implementation {
            Implementation::OuterProduct(outer) => {
                assert_eq!((outer.rows, outer.cols, outer.pipe_regs), (16, 64, 7));
            }
            _ => panic!("wrong implementation family"),
        }
    }

    #[test]
    fn outer_product_rejects_other_family_parameters() {
        let err = parse_config(&[
            "tensorcore",
            "gemm",
            "--impl",
            "outer",
            "--vector-size",
            "32",
            "--m",
            "32",
            "--n",
            "32",
            "--k",
            "32",
        ])
        .unwrap_err();
        assert!(err.contains("--impl mxcore"));

        let err = parse_config(&[
            "tensorcore",
            "gemm",
            "--pipe-regs",
            "3",
            "--m",
            "32",
            "--n",
            "32",
            "--k",
            "32",
        ])
        .unwrap_err();
        assert!(err.contains("--impl outer"));
    }

    #[test]
    fn mx_formats_are_not_family_specific() {
        // The format is a datapath knob, so an outer-product array runs FP4.
        let cfg = parse_config(&[
            "tensorcore",
            "gemm",
            "--impl",
            "outer",
            "--mx-format",
            "fp4",
            "--m",
            "32",
            "--n",
            "32",
            "--k",
            "32",
        ])
        .unwrap();
        let widths = cfg.memory.widths();
        assert_eq!(widths.act.bits, 4);
        assert_eq!(widths.act.block, 32);
        assert_eq!(widths.weight, widths.act);
        // The result is quantized to the operand format unless told otherwise.
        assert_eq!(widths.result, widths.act);
    }

    #[test]
    fn no_quantize_keeps_the_accumulator_format() {
        let cfg = parse_config(&[
            "tensorcore",
            "gemm",
            "--datapath",
            "fp4-e2m1",
            "--no-quantize",
            "--m",
            "32",
            "--n",
            "32",
            "--k",
            "32",
        ])
        .unwrap();
        let widths = cfg.memory.widths();
        assert_eq!(widths.act.bits, 4);
        assert_eq!(widths.result.bits, 32, "fp32 accumulator kept");
        assert_eq!(widths.result.block, 0);
    }
}
