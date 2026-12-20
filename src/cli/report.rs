//! Result reporting.

use std::process::ExitCode;

use crate::config::PRESETS;
use crate::sim::Error;
use crate::stats::Stats;

pub(crate) fn report(result: Result<Stats, Error>, json: bool) -> ExitCode {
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

pub(crate) fn print_presets() {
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
