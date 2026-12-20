use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use systolic_scale::{ArchPreset, Conv2d, Gemm, ScaleIni, SimConfig, PRESETS};

const DEFAULT_DRAM: &str = "configs/ddr4_2400.yaml";

#[derive(Parser)]
#[command(
    name = "systolic-scale",
    version,
    about = "Systolic-array accelerator simulator (SCALE-style) with a cycle-accurate DRAM backend"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Simulate a dense GEMM (C[M,N] += A[M,K] * B[K,N]).
    Gemm {
        #[command(flatten)]
        common: Common,
        /// Output rows (M).
        #[arg(long)]
        m: usize,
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
    /// List the built-in architecture templates.
    Presets,
}

#[derive(Args)]
struct Common {
    /// Architecture template (see `presets`). Every field below overrides it.
    #[arg(long, conflicts_with = "scale_config")]
    preset: Option<String>,
    /// SCALE-Sim `.cfg` file to use as the base configuration.
    #[arg(long, conflicts_with = "preset")]
    scale_config: Option<PathBuf>,
    /// Ramulator 2.1 YAML configuration.
    #[arg(long)]
    dram: Option<PathBuf>,
    #[arg(long)]
    height: Option<usize>,
    #[arg(long)]
    width: Option<usize>,
    /// Dataflow: ws | os | is | ws-os.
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
    fn into_config(self) -> Result<(SimConfig, bool), String> {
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

fn report(result: Result<systolic_scale::Stats, systolic_scale::Error>, json: bool) -> ExitCode {
    match result {
        Ok(stats) => {
            if json {
                match serde_json::to_string_pretty(&stats) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("error: failed to serialize stats: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!("{stats}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_presets() {
    println!(
        "{:<14} {:<7} {:>7} {:>10} {:>6} {:>8}  DESCRIPTION",
        "NAME", "FLOW", "ARRAY", "SRAM(KiB)", "ELEM", "B/CYCLE"
    );
    for p in PRESETS {
        println!(
            "{:<14} {:<7} {:>7} {:>10} {:>6} {:>8}  {}",
            p.name,
            p.dataflow.as_str(),
            format!("{}x{}", p.height, p.width),
            p.sram_kb,
            p.elem_bytes,
            p.bytes_per_cycle,
            p.description
        );
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let (gemm, common) = match cli.cmd {
        Cmd::Presets => {
            print_presets();
            return ExitCode::SUCCESS;
        }
        Cmd::Gemm { common, m, n, k } => (Gemm::new(m, n, k), common),
        Cmd::Conv {
            common,
            h,
            w,
            c,
            k,
            r,
            s,
            stride,
            padding,
        } => {
            let conv = Conv2d {
                h,
                w,
                c,
                k,
                r,
                s,
                stride,
                padding,
            };
            let (oh, ow) = conv.output_dims();
            let g = conv.to_gemm();
            eprintln!(
                "conv {}x{}x{} kernel {}x{} -> out {}x{}x{} == GEMM {}x{}x{}",
                h, w, c, r, s, oh, ow, k, g.m, g.n, g.k
            );
            (g, common)
        }
    };

    let (cfg, json) = match common.into_config() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    report(systolic_scale::simulate(&cfg, gemm), json)
}
