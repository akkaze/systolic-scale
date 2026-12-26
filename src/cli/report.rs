//! Result reporting.

use std::process::ExitCode;

use serde::Serialize;

use crate::config::{ElemWidth, Implementation, SimConfig, MX_PRESETS, OUTER_PRESETS, PRESETS};
use crate::sim::Error;
use crate::stats::Stats;
use crate::workload::BatchedGemm;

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

    let peak = cfg.implementation.peak_macs_per_cycle(&cfg.memory) as f64;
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

/// One batch row in a batched GEMV report.
#[derive(Serialize)]
struct BatchRow {
    batch: usize,
    cycles: u64,
    compute_cycles: u64,
    stall_cycles: u64,
    time_us: f64,
    gops: f64,
    dram_read_bytes: u64,
    dram_write_bytes: u64,
}

#[derive(Serialize)]
struct BatchReport {
    m: usize,
    n: usize,
    k: usize,
    batches: usize,
    share_weights: bool,
    array_height: usize,
    array_width: usize,
    dataflow: String,
    implementation: String,
    /// Widest spread between the slowest and the fastest batch: with shared
    /// weights the first batch pays the cold misses and the rest is steady
    /// state, with per-batch weights every batch looks like the first.
    cycles_min: u64,
    cycles_max: u64,
    totals: Totals,
    per_batch: Vec<BatchRow>,
}

/// Report a batched GEMV (per-batch + aggregate).
pub(crate) fn report_batch(
    cfg: &SimConfig,
    batch: &BatchedGemm,
    result: Result<Vec<Stats>, Error>,
    json: bool,
) -> ExitCode {
    let results = match result {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let per_batch: Vec<BatchRow> = results
        .iter()
        .enumerate()
        .map(|(i, s)| BatchRow {
            batch: i,
            cycles: s.total_cycles,
            compute_cycles: s.compute_cycles,
            stall_cycles: s.stall_cycles,
            time_us: s.total_time_ns / 1000.0,
            gops: s.achieved_gops,
            dram_read_bytes: s.dram_read_bytes,
            dram_write_bytes: s.dram_write_bytes,
        })
        .collect();

    let macs: u64 = results.iter().map(|s| s.macs).sum();
    let ops: u64 = results.iter().map(|s| s.ops).sum();
    let cycles: u64 = results.iter().map(|s| s.total_cycles).sum();
    let time_ns: f64 = results.iter().map(|s| s.total_time_ns).sum();
    let reads: u64 = results.iter().map(|s| s.dram_read_bytes).sum();
    let writes: u64 = results.iter().map(|s| s.dram_write_bytes).sum();
    let cycles_min = results.iter().map(|s| s.total_cycles).min().unwrap_or(0);
    let cycles_max = results.iter().map(|s| s.total_cycles).max().unwrap_or(0);

    let peak = cfg.implementation.peak_macs_per_cycle(&cfg.memory) as f64;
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

    let report = BatchReport {
        m: batch.gemm.m,
        n: batch.gemm.n,
        k: batch.gemm.k,
        batches: batch.batches,
        share_weights: batch.share_weights,
        array_height: cfg.implementation.tin(),
        array_width: cfg.implementation.tout(),
        dataflow: results
            .first()
            .map(|s| s.dataflow.clone())
            .unwrap_or_default(),
        implementation: cfg.implementation.label(&cfg.memory),
        cycles_min,
        cycles_max,
        totals,
        per_batch,
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize batch report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "batched GEMV {} x GEMM {}x{}x{}  weights {}  {}  array {}x{}",
        report.batches,
        report.m,
        report.n,
        report.k,
        if report.share_weights {
            "shared"
        } else {
            "per-batch"
        },
        report.implementation,
        report.array_height,
        report.array_width
    );
    println!(
        "{:<7} {:>12} {:>10} {:>10} {:>11} {:>8} {:>16}",
        "BATCH", "CYCLES", "COMPUTE", "STALL", "TIME(us)", "GOPS", "DRAM(B r/w)"
    );
    for b in &report.per_batch {
        println!(
            "{:<7} {:>12} {:>10} {:>10} {:>11.3} {:>8.1} {:>16}",
            b.batch,
            b.cycles,
            b.compute_cycles,
            b.stall_cycles,
            b.time_us,
            b.gops,
            format!("{}/{}", b.dram_read_bytes, b.dram_write_bytes)
        );
    }
    let t = &report.totals;
    println!(
        "{:<7} {:>12} {:>10} {:>10} {:>11.3} {:>8.1} {:>16}",
        "TOTAL",
        t.total_cycles,
        "-",
        "-",
        t.total_time_ns / 1000.0,
        t.achieved_gops,
        format!("{}/{}", t.dram_read_bytes, t.dram_write_bytes)
    );
    println!(
        "  MACs {}  overall {:.1}%  bandwidth {:.1}%  per-batch cycles {} .. {}",
        t.macs,
        t.overall_utilization * 100.0,
        t.bandwidth_utilization * 100.0,
        report.cycles_min,
        report.cycles_max
    );
    if report.share_weights && !matches!(cfg.implementation, Implementation::Systolic(_)) {
        println!(
            "  note: {} 没有跨批缓存，shared 权重在这里不省流量",
            report.implementation
        );
    }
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
        let elem = ElemWidth::of(p.src.elem_type(), p.block_size);
        println!(
            "{:<14} {:<7} {:>7} {:>9} {:>8}  {}",
            p.name,
            p.src.to_string(),
            format!("{}x{}", p.mx.vector_size, p.mx.npe),
            // One 1000-MAC tile of K = 4 blocks, i.e. what a 1K-MAC config
            // issues per output tile in the reference runs.
            p.mx.iterations_per_tile(p.mx.vector_size * 4, elem),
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
