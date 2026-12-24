//! Result reporting.

use std::process::ExitCode;

use serde::Serialize;

use crate::config::{SimConfig, MX_PRESETS, OUTER_PRESETS, PRESETS};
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

/// Per-layer row in a topology report.
#[derive(Serialize)]
struct LayerRow {
    name: String,
    m: usize,
    n: usize,
    k: usize,
    cycles: u64,
    time_us: f64,
    gops: f64,
    dram_read_bytes: u64,
}

/// Aggregate over all layers.
#[derive(Serialize)]
struct Totals {
    layers: usize,
    macs: u64,
    ops: u64,
    total_cycles: u64,
    total_time_ns: f64,
    dram_read_bytes: u64,
    dram_write_bytes: u64,
    overall_utilization: f64,
    bandwidth_utilization: f64,
    achieved_gops: f64,
}

#[derive(Serialize)]
struct TopologyReport {
    name: String,
    array_height: usize,
    array_width: usize,
    dataflow: String,
    totals: Totals,
    layers: Vec<LayerRow>,
}

/// Report a multi-layer topology run (per-layer + aggregate).
pub(crate) fn report_topology(
    name: &str,
    cfg: &SimConfig,
    results: &[(String, Stats)],
    json: bool,
) -> ExitCode {
    let layers: Vec<LayerRow> = results
        .iter()
        .map(|(lname, s)| LayerRow {
            name: lname.clone(),
            m: s.m,
            n: s.n,
            k: s.k,
            cycles: s.total_cycles,
            time_us: s.total_time_ns / 1000.0,
            gops: s.achieved_gops,
            dram_read_bytes: s.dram_read_bytes,
        })
        .collect();

    let macs: u64 = results.iter().map(|(_, s)| s.macs).sum();
    let ops: u64 = results.iter().map(|(_, s)| s.ops).sum();
    let cycles: u64 = results.iter().map(|(_, s)| s.total_cycles).sum();
    let time_ns: f64 = results.iter().map(|(_, s)| s.total_time_ns).sum();
    let reads: u64 = results.iter().map(|(_, s)| s.dram_read_bytes).sum();
    let writes: u64 = results.iter().map(|(_, s)| s.dram_write_bytes).sum();

    let peak = cfg.implementation.peak_macs_per_cycle() as f64;
    let totals = Totals {
        layers: results.len(),
        macs,
        ops,
        total_cycles: cycles,
        total_time_ns: time_ns,
        dram_read_bytes: reads,
        dram_write_bytes: writes,
        overall_utilization: if cycles == 0 || peak == 0.0 {
            0.0
        } else {
            macs as f64 / (cycles as f64 * peak)
        },
        bandwidth_utilization: if cycles == 0 || cfg.memory.bytes_per_cycle <= 0.0 {
            0.0
        } else {
            (reads + writes) as f64 / (cycles as f64 * cfg.memory.bytes_per_cycle)
        },
        achieved_gops: if time_ns <= 0.0 {
            0.0
        } else {
            ops as f64 / time_ns
        },
    };

    let dataflow = results
        .first()
        .map(|(_, s)| s.dataflow.clone())
        .unwrap_or_default();
    let report = TopologyReport {
        name: name.to_string(),
        array_height: cfg.implementation.tin(),
        array_width: cfg.implementation.tout(),
        dataflow,
        totals,
        layers,
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize topology report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "topology \"{}\"  {} layers  array {}x{}  dataflow {}",
        report.name, report.totals.layers, report.array_height, report.array_width, report.dataflow
    );
    println!(
        "{:<14} {:>7} {:>7} {:>7} {:>12} {:>11} {:>8}",
        "LAYER", "M", "N", "K", "CYCLES", "TIME(us)", "GOPS"
    );
    for l in &report.layers {
        println!(
            "{:<14} {:>7} {:>7} {:>7} {:>12} {:>11.3} {:>8.1}",
            l.name, l.m, l.n, l.k, l.cycles, l.time_us, l.gops
        );
    }
    let t = &report.totals;
    println!(
        "{:<14} {:>7} {:>7} {:>7} {:>12} {:>11.3} {:>8.1}",
        "TOTAL",
        "-",
        "-",
        "-",
        t.total_cycles,
        t.total_time_ns / 1000.0,
        t.achieved_gops
    );
    println!(
        "  MACs {}  DRAM {} B read / {} B write  overall {:.1}%  bandwidth {:.1}%",
        t.macs,
        t.dram_read_bytes,
        t.dram_write_bytes,
        t.overall_utilization * 100.0,
        t.bandwidth_utilization * 100.0
    );
    ExitCode::SUCCESS
}

pub(crate) fn print_presets() {
    println!(
        "{:<14} {:<7} {:>7} {:>10} {:>6} {:>8} {:>6}  DESCRIPTION",
        "NAME", "FLOW", "ARRAY", "SRAM(KiB)", "DATAPATH", "B/CYCLE", "TOKENS"
    );
    for p in PRESETS {
        println!(
            "{:<14} {:<7} {:>7} {:>10} {:>10} {:>8} {:>6}  {}",
            p.name,
            p.dataflow.to_string(),
            format!("{}x{}", p.height, p.width),
            p.sram_kb,
            p.datapath.name(),
            p.bytes_per_cycle,
            p.tokens.map_or("-".to_string(), |t| t.to_string()),
            p.description
        );
    }
    println!();
    println!("MX tensor cores (--impl mxcore)");
    println!(
        "{:<14} {:<7} {:>7} {:>9} {:>8}  DESCRIPTION",
        "NAME", "FORMAT", "ARRAY", "BEATS/TILE", "REUSE"
    );
    for p in MX_PRESETS {
        println!(
            "{:<14} {:<7} {:>7} {:>9} {:>8}  {}",
            p.name,
            p.mx.src.to_string(),
            format!("{}x{}", p.mx.vector_size, p.mx.npe),
            // One 1000-MAC tile of K = 4 blocks, i.e. what a 1K-MAC config
            // issues per output tile in the reference runs.
            p.mx.iterations_per_tile(p.mx.vector_size * 4),
            p.mx.reuse,
            p.description
        );
    }
    println!();
    println!("Broadcast outer-product arrays (--impl outer)");
    println!(
        "{:<14} {:>7} {:>7} {:>10} {:>8}  DESCRIPTION",
        "NAME", "ARRAY", "LATENCY", "SRAM(KiB)", "DATAPATH"
    );
    for p in OUTER_PRESETS {
        println!(
            "{:<14} {:>7} {:>7} {:>10} {:>8}  {}",
            p.name,
            format!("{}x{}", p.outer.rows, p.outer.cols),
            p.outer.pipe_regs,
            p.sram_kb,
            p.datapath.name(),
            p.description
        );
    }
}
