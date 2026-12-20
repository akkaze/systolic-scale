//! Simulation statistics.
//!
//! The cycle and utilization figures follow SCALE-Sim's reporting conventions:
//! `compute_cycles` is the 0-based index of the last demand row, `mapping
//! efficiency` is the average share of MACs that do useful work per fold, and
//! `compute utilization` is the average `useful MACs / array slots` per fold.

use serde::{Deserialize, Serialize};

/// Result of a simulation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stats {
    // Problem geometry.
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub array_height: usize,
    pub array_width: usize,
    pub dataflow: String,

    // Work and time.
    pub folds: u64,
    pub macs: u64,
    pub ops: u64,
    pub compute_cycles: u64,
    pub stall_cycles: u64,
    pub total_cycles: u64,
    pub total_time_ns: f64,

    // Off-chip traffic (charged in whole DRAM transactions).
    pub dram_read_bytes: u64,
    pub dram_write_bytes: u64,
    pub dram_read_requests: u64,
    pub dram_write_requests: u64,

    // On-chip buffer behaviour.
    pub sram_ifmap_reads: u64,
    pub sram_filter_reads: u64,
    pub sram_ofmap_writes: u64,
    pub sram_hits: u64,
    pub sram_misses: u64,

    // Derived.
    pub mapping_efficiency: f64,
    pub compute_utilization: f64,
    pub overall_utilization: f64,
    pub bandwidth_utilization: f64,
    pub achieved_gops: f64,
}

impl Stats {
    /// An all-zero report for the given problem and array geometry.
    pub(crate) fn new(m: usize, n: usize, k: usize, height: usize, width: usize, dataflow: String) -> Self {
        Self {
            m,
            n,
            k,
            array_height: height,
            array_width: width,
            dataflow,
            folds: 0,
            macs: 0,
            ops: 0,
            compute_cycles: 0,
            stall_cycles: 0,
            total_cycles: 0,
            total_time_ns: 0.0,
            dram_read_bytes: 0,
            dram_write_bytes: 0,
            dram_read_requests: 0,
            dram_write_requests: 0,
            sram_ifmap_reads: 0,
            sram_filter_reads: 0,
            sram_ofmap_writes: 0,
            sram_hits: 0,
            sram_misses: 0,
            mapping_efficiency: 0.0,
            compute_utilization: 0.0,
            overall_utilization: 0.0,
            bandwidth_utilization: 0.0,
            achieved_gops: 0.0,
        }
    }

    /// Fill in derived metrics from the raw counters.
    ///
    /// `clock_ratio` is DRAM cycles per array cycle, which also converts the
    /// DRAM clock period back into array cycles.
    pub(crate) fn finalize(&mut self, bytes_per_cycle: f64, tck_ns: f64, clock_ratio: u64) {
        self.total_cycles = self.compute_cycles + self.stall_cycles;
        let ratio = clock_ratio.max(1) as f64;
        self.total_time_ns = self.total_cycles as f64 * tck_ns / ratio;

        let peak_macs_per_cycle = (self.array_height * self.array_width) as f64;
        self.overall_utilization = if self.total_cycles == 0 || peak_macs_per_cycle == 0.0 {
            0.0
        } else {
            self.macs as f64 / (self.total_cycles as f64 * peak_macs_per_cycle)
        };

        let moved = (self.dram_read_bytes + self.dram_write_bytes) as f64;
        self.bandwidth_utilization = if self.total_cycles == 0 || bytes_per_cycle <= 0.0 {
            0.0
        } else {
            moved / (self.total_cycles as f64 * bytes_per_cycle)
        };

        self.achieved_gops = if self.total_time_ns <= 0.0 {
            0.0
        } else {
            // ops / ns == GOPS
            self.ops as f64 / self.total_time_ns
        };
    }
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "GEMM {m}x{n}x{k}  array {h}x{w}  dataflow {df}",
            m = self.m,
            n = self.n,
            k = self.k,
            h = self.array_height,
            w = self.array_width,
            df = self.dataflow
        )?;
        writeln!(f, "  folds              : {}", self.folds)?;
        writeln!(f, "  MACs               : {}", self.macs)?;
        writeln!(f, "  compute cycles     : {}", self.compute_cycles)?;
        writeln!(f, "  stall cycles       : {}", self.stall_cycles)?;
        writeln!(f, "  total cycles       : {}", self.total_cycles)?;
        writeln!(
            f,
            "  total time         : {:.3} us",
            self.total_time_ns / 1000.0
        )?;
        writeln!(
            f,
            "  SRAM reads         : ifmap {} / filter {} / ofmap writes {}",
            self.sram_ifmap_reads, self.sram_filter_reads, self.sram_ofmap_writes
        )?;
        writeln!(
            f,
            "  SRAM hit / miss    : {} / {}",
            self.sram_hits, self.sram_misses
        )?;
        writeln!(
            f,
            "  DRAM read          : {} B ({} reqs)",
            self.dram_read_bytes, self.dram_read_requests
        )?;
        writeln!(
            f,
            "  DRAM write         : {} B ({} reqs)",
            self.dram_write_bytes, self.dram_write_requests
        )?;
        writeln!(
            f,
            "  mapping efficiency : {:.1}%",
            self.mapping_efficiency * 100.0
        )?;
        writeln!(
            f,
            "  compute utilization: {:.1}%",
            self.compute_utilization * 100.0
        )?;
        writeln!(
            f,
            "  overall utilization: {:.1}%",
            self.overall_utilization * 100.0
        )?;
        writeln!(
            f,
            "  bandwidth util.    : {:.1}%",
            self.bandwidth_utilization * 100.0
        )?;
        write!(f, "  throughput         : {:.1} GOPS", self.achieved_gops)
    }
}
