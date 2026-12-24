//! Compare all seven dataflows on one GEMM.
//!
//! Runs the same GEMM with every supported dataflow and prints a side-by-side
//! table of compute / stall / total cycles, DRAM traffic and throughput.
//!
//! Run with:
//! ```text
//! cargo run --example dataflow_compare
//! ```

use std::str::FromStr;

use tensorcore_sim::{Dataflow, Gemm, Implementation, SimConfig, Stats};

const DATAFLOWS: &[&str] = &["ws", "os", "is", "ws-os", "ws-is", "as-os", "rs"];

fn run(df: &str, m: usize, n: usize, k: usize) -> Stats {
    let mut cfg = SimConfig::default();
    if let Implementation::Systolic(array) = &mut cfg.implementation {
        array.height = 4;
        array.width = 4;
        array.dataflow = Dataflow::from_str(df).expect("known dataflow");
    }
    cfg.memory.sram_kb = 16; // small enough that residency matters
    tensorcore_sim::run_gemm(cfg, Gemm::new(m, n, k)).expect("simulation runs")
}

fn main() {
    let (m, n, k) = (128, 128, 128);
    println!("GEMM {m}×{n}×{k} on a 4×4 array, 16 KiB SRAM, DDR4-2400\n");

    println!(
        "{:<7} {:>8} {:>8} {:>8} {:>10} {:>8} {:>7}",
        "dataflow", "compute", "stall", "total", "DRAM_R MB", "util%", "GOPS"
    );
    println!("{}", "-".repeat(66));

    for df in DATAFLOWS {
        let s = run(df, m, n, k);
        println!(
            "{:<7} {:>8} {:>8} {:>8} {:>10.1} {:>8.1} {:>7.1}",
            df,
            s.compute_cycles,
            s.stall_cycles,
            s.total_cycles,
            s.dram_read_bytes as f64 / (1024.0 * 1024.0),
            s.overall_utilization * 100.0,
            s.achieved_gops,
        );
    }
}
