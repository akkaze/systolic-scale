//! Command-line entry point.

mod args;
mod report;

use std::process::ExitCode;

use clap::Parser;

use crate::simulate;
use crate::workload::{Conv2d, Gemm};

use args::{Cli, Cmd};

/// Parse arguments, run one simulation and report the result.
pub fn run() -> ExitCode {
    let cli = Cli::parse();
    let (gemm, common) = match cli.cmd {
        Cmd::Presets => {
            report::print_presets();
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

    report::report(simulate(&cfg, gemm), json)
}
