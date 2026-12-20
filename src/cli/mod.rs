//! Command-line entry point.

mod args;
mod report;

use std::path::Path;
use std::process::ExitCode;

use clap::Parser;

use crate::simulate;
use crate::workload::{Conv2d, Gemm, Topology};

use args::{Cli, Cmd};

/// Parse arguments, run one simulation and report the result.
pub fn run() -> ExitCode {
    let cli = Cli::parse();
    let (gemm, common) = match cli.cmd {
        Cmd::Topology { common, file } => return run_topology(common, &file),
        Cmd::Presets => {
            report::print_presets();
            return ExitCode::SUCCESS;
        }
        Cmd::Gemm { common, m, n, k } => {
            // `M` is the token count for decode templates, so presets may
            // supply a default and leave `--m` optional.
            let m = match m.or_else(|| common.preset_tokens()) {
                Some(m) => m,
                None => {
                    eprintln!("error: missing --m (no default token count for this configuration)");
                    return ExitCode::FAILURE;
                }
            };
            (Gemm::new(m, n, k), common)
        }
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

    report::report(simulate(&cfg, gemm), json)
}

/// Run every layer of a topology file and report per-layer plus aggregate
/// results.
fn run_topology(common: args::Common, file: &Path) -> ExitCode {
    let (cfg, json) = match common.into_config() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let path = match file.to_str() {
        Some(p) => p,
        None => {
            eprintln!("error: topology path is not valid UTF-8");
            return ExitCode::FAILURE;
        }
    };
    let topo = match Topology::from_file(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut results = Vec::with_capacity(topo.layers.len());
    for layer in &topo.layers {
        match simulate(&cfg, layer.gemm) {
            Ok(stats) => results.push((layer.name.clone(), stats)),
            Err(e) => {
                eprintln!("error: layer `{}`: {e}", layer.name);
                return ExitCode::FAILURE;
            }
        }
    }
    report::report_topology(&topo.name, &cfg, &results, json)
}
