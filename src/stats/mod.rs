//! Simulation statistics.
//!
//! The cycle and utilization figures follow SCALE-Sim's reporting conventions:
//! `compute_cycles` is the 0-based index of the last demand row, `mapping
//! efficiency` is the average share of MACs that do useful work per fold, and
//! `compute utilization` is the average `useful MACs / array slots` per fold.

use serde::{Deserialize, Serialize};

use crate::config::{DramBind, GroupBalance, Layouts, Reduction};

mod mx;
mod outer;

pub use mx::MxStats;
pub use outer::OuterProductStats;

/// Operand names in the order `layout_groups` reports them.
const OPERANDS: [&str; 3] = ["ifmap", "filter", "ofmap"];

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
    /// Which implementation this run describes, family plus variant, e.g.
    /// `systolic ws` or `mxcore vs32xnpe32 reuse64 fp8-e5m2 b32`.
    pub implementation: String,
    /// Element format of the datapath, e.g. `fp32` or `fp4-e2m1:fp4-e2m1:fp32`.
    pub element_format: String,
    /// Bytes of the run that are shared-exponent scales rather than elements;
    /// zero for a datapath without a microscaling format.
    pub scale_bytes: u64,
    /// MX tensor-core detail; `None` for other families.
    pub mx: Option<MxStats>,
    /// Broadcast outer-product detail; `None` for other families.
    pub outer: Option<OuterProductStats>,

    // Work and time.
    pub folds: u64,
    pub macs: u64,
    pub ops: u64,
    pub compute_cycles: u64,
    pub stall_cycles: u64,
    /// Array cycles lost to on-chip bank conflicts.
    pub sram_cycles: u64,
    /// How the split-K partials were combined, and what it cost on chip. The
    /// DRAM side of a round-trip reduction is already in `stall_cycles`.
    pub reduction: Reduction,
    pub reduction_cycles: u64,
    /// Why the on-chip tree could not be used, when it was asked for.
    pub reduction_note: String,
    /// One-off cost of converting the tensors into a blocked layout.
    pub layout_conversion_bytes: u64,
    pub layout_conversion_cycles: u64,
    /// MAC slots available per cycle of the *implementation*, which is the
    /// array geometry for a systolic run and the packed dot-product width for
    /// an MX core. Derived utilization uses this, never a hard-coded shape.
    pub peak_macs_per_cycle: usize,
    pub total_cycles: u64,
    pub total_time_ns: f64,

    // Parallelism configuration.
    pub clusters: usize,
    pub split: String,
    pub sram_banks: usize,
    pub sram_bank_width_b: usize,
    /// Address generator of each operand.
    pub layout: Layouts,
    /// Independent transfer streams a cycle can spread over: the DRAM channel
    /// count and the SRAM bank × port count express the same thing.
    pub ports: usize,

    // Off-chip traffic (charged in whole DRAM transactions).
    pub dram_read_bytes: u64,
    pub dram_write_bytes: u64,
    pub dram_read_requests: u64,
    pub dram_write_requests: u64,
    /// Channels of the instantiated memory system (one per controller).
    pub dram_channels: usize,
    pub dram_interleave_bits: usize,
    /// How requests were bound to those channels.
    pub dram_bind: DramBind,
    /// Static slices per operand and how they spread over the channels, in
    /// `ifmap, filter, ofmap` order. Empty when no lanes were requested.
    pub layout_groups: Vec<GroupBalance>,
    /// Per-channel bytes, derived from the address bits of every request.
    /// Empty when the channel mapper is not cache-line interleaving.
    pub dram_channel_read_bytes: Vec<u64>,
    pub dram_channel_write_bytes: Vec<u64>,

    // On-chip buffer behaviour.
    pub sram_ifmap_reads: u64,
    pub sram_filter_reads: u64,
    pub sram_ofmap_writes: u64,
    pub sram_hits: u64,
    pub sram_misses: u64,
    /// Array cycles whose accesses collided in one bank.
    pub sram_conflicted_rows: u64,
    /// Most requests one bank served in a single cycle.
    pub sram_peak_bank_load: usize,

    // Derived.
    pub mapping_efficiency: f64,
    pub compute_utilization: f64,
    pub overall_utilization: f64,
    pub bandwidth_utilization: f64,
    pub achieved_gops: f64,
}

impl Stats {
    /// An all-zero report for the given problem and array geometry.
    pub(crate) fn new(
        m: usize,
        n: usize,
        k: usize,
        height: usize,
        width: usize,
        dataflow: String,
    ) -> Self {
        Self {
            m,
            n,
            k,
            array_height: height,
            array_width: width,
            dataflow,
            implementation: String::new(),
            element_format: String::new(),
            scale_bytes: 0,
            mx: None,
            outer: None,
            folds: 0,
            macs: 0,
            ops: 0,
            compute_cycles: 0,
            stall_cycles: 0,
            sram_cycles: 0,
            reduction: Reduction::Dram,
            reduction_cycles: 0,
            reduction_note: String::new(),
            layout_conversion_bytes: 0,
            layout_conversion_cycles: 0,
            total_cycles: 0,
            peak_macs_per_cycle: 0,
            total_time_ns: 0.0,
            clusters: 1,
            split: "n".to_string(),
            sram_banks: 0,
            sram_bank_width_b: 0,
            layout: Layouts::default(),
            ports: 0,
            dram_read_bytes: 0,
            dram_write_bytes: 0,
            dram_read_requests: 0,
            dram_write_requests: 0,
            dram_channels: 0,
            dram_interleave_bits: 0,
            dram_bind: DramBind::Interleave,
            layout_groups: Vec::new(),
            dram_channel_read_bytes: Vec::new(),
            dram_channel_write_bytes: Vec::new(),
            sram_ifmap_reads: 0,
            sram_filter_reads: 0,
            sram_ofmap_writes: 0,
            sram_hits: 0,
            sram_misses: 0,
            sram_conflicted_rows: 0,
            sram_peak_bank_load: 0,
            mapping_efficiency: 0.0,
            compute_utilization: 0.0,
            overall_utilization: 0.0,
            bandwidth_utilization: 0.0,
            achieved_gops: 0.0,
        }
    }

    /// Warnings about how the static slices landed on the transfer streams. A
    /// slice count is a parameter, so it does not have to divide the stream
    /// count: when it does not, the imbalance is reported rather than smoothed
    /// away.
    pub fn binding_notes(&self) -> Vec<String> {
        let ports = self.ports.max(1);
        let mut notes = Vec::new();
        for (name, g) in OPERANDS.iter().zip(&self.layout_groups) {
            if g.groups == 0 {
                continue;
            }
            if g.idle_ports() {
                notes.push(format!(
                    "{name}: {} slices for {ports} ports, {} port(s) idle",
                    g.groups,
                    ports.saturating_sub(g.groups)
                ));
            } else if !g.balanced() {
                notes.push(format!(
                    "{name}: {} slices over {ports} ports, {}..{} each",
                    g.groups, g.per_port_min, g.per_port_max
                ));
            }
            if g.per_cycle > 0 && g.per_cycle < ports {
                notes.push(format!(
                    "{name}: only {} slice(s) per cycle for {ports} ports",
                    g.per_cycle
                ));
            } else if g.per_cycle > ports {
                notes.push(format!(
                    "{name}: {} slices per cycle share {ports} ports",
                    g.per_cycle
                ));
            }
        }
        notes
    }

    /// Fill in derived metrics from the raw counters.
    ///
    /// `clock_ratio` is DRAM cycles per array cycle, which also converts the
    /// DRAM clock period back into array cycles.
    pub(crate) fn finalize(&mut self, bytes_per_cycle: f64, tck_ns: f64, clock_ratio: u64) {
        self.total_cycles = self.compute_cycles
            + self.stall_cycles
            + self.sram_cycles
            + self.reduction_cycles
            + self.layout_conversion_cycles;
        let ratio = clock_ratio.max(1) as f64;
        self.total_time_ns = self.total_cycles as f64 * tck_ns / ratio;

        let peak = if self.peak_macs_per_cycle > 0 {
            self.peak_macs_per_cycle as f64
        } else {
            (self.array_height * self.array_width * self.clusters.max(1)) as f64
        };
        self.overall_utilization = if self.total_cycles == 0 || peak == 0.0 {
            0.0
        } else {
            self.macs as f64 / (self.total_cycles as f64 * peak)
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
        let implementation = if self.implementation.is_empty() {
            format!(
                "systolic {} (Tin {}, Tout {})",
                self.dataflow, self.array_height, self.array_width
            )
        } else {
            format!(
                "{} (Tin {}, Tout {})",
                self.implementation, self.array_height, self.array_width
            )
        };
        writeln!(
            f,
            "GEMM {m}x{n}x{k}  {implementation}",
            m = self.m,
            n = self.n,
            k = self.k
        )?;
        if let Some(mx) = &self.mx {
            writeln!(
                f,
                "  mx tile loop       : {} x {} tiles, {} beats/tile, {} beats total",
                mx.row_tiles,
                mx.col_tiles,
                mx.iterations / (mx.row_tiles * mx.col_tiles).max(1) as u64,
                mx.iterations
            )?;
            writeln!(
                f,
                "  mx operands        : {} B in ({}, {}), {} B out",
                mx.operand_bytes,
                mx.format,
                if mx.block_size > 0 {
                    format!(
                        "blocks of {}{}",
                        mx.block_size,
                        if mx.quantize { ", quantized" } else { "" }
                    )
                } else {
                    "no shared scale".to_string()
                },
                mx.result_bytes
            )?;
            writeln!(f, "  mx stream cycles   : {}", mx.stream_cycles)?;
        }
        if let Some(outer) = &self.outer {
            writeln!(
                f,
                "  outer tiles        : {} x {} tiles, {} outer products",
                outer.row_tiles, outer.col_tiles, outer.issue_cycles
            )?;
            writeln!(
                f,
                "  outer broadcasts   : A fan-out {} / B fan-out {}, source buses {}b / {}b",
                outer.activation_fanout,
                outer.weight_fanout,
                outer.activation_bus_bits,
                outer.weight_bus_bits
            )?;
            writeln!(
                f,
                "  outer latency      : {} cycle(s), paid once after the last issue",
                outer.pipe_regs
            )?;
        }
        // Only a microscaling datapath has anything to say here; a plain run
        // keeps the report it always had.
        if self.scale_bytes > 0 {
            writeln!(
                f,
                "  element format     : {} ({} scale bytes)",
                self.element_format, self.scale_bytes
            )?;
        }
        writeln!(f, "  folds              : {}", self.folds)?;
        writeln!(f, "  MACs               : {}", self.macs)?;
        writeln!(f, "  compute cycles     : {}", self.compute_cycles)?;
        writeln!(f, "  stall cycles       : {}", self.stall_cycles)?;
        if self.sram_cycles > 0 || self.sram_banks > 0 {
            writeln!(
                f,
                "  SRAM bank cycles   : {} ({} conflicted cycles, peak {}/bank)",
                self.sram_cycles, self.sram_conflicted_rows, self.sram_peak_bank_load
            )?;
        }
        if self.layout_conversion_bytes > 0 {
            writeln!(
                f,
                "  layout conversion  : {} B, {} cycles",
                self.layout_conversion_bytes, self.layout_conversion_cycles
            )?;
        }
        if self.reduction_cycles > 0 || !self.reduction_note.is_empty() {
            writeln!(
                f,
                "  reduction          : {} cycles ({})",
                self.reduction_cycles, self.reduction
            )?;
            if !self.reduction_note.is_empty() {
                writeln!(f, "  reduction note     : {}", self.reduction_note)?;
            }
        }
        writeln!(f, "  layout             : {}", self.layout)?;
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
        if self.dram_channels > 0 {
            writeln!(
                f,
                "  DRAM channels      : {} ({} binding, interleave bits {})",
                self.dram_channels, self.dram_bind, self.dram_interleave_bits
            )?;
        }
        if !self.dram_channel_read_bytes.is_empty() {
            let min = self.dram_channel_read_bytes.iter().min().unwrap_or(&0);
            let max = self.dram_channel_read_bytes.iter().max().unwrap_or(&0);
            writeln!(
                f,
                "  channel read spread: {} .. {} B over {} channels",
                min,
                max,
                self.dram_channel_read_bytes.len()
            )?;
        }
        // Slices only mean something once channels or banks exist; with no
        // transfer streams configured the block would report "over 0 ports".
        if !self.layout_groups.is_empty() && self.ports > 0 {
            let parts: Vec<String> = OPERANDS
                .iter()
                .zip(&self.layout_groups)
                .map(|(name, g)| format!("{name} {}", g.label()))
                .collect();
            writeln!(
                f,
                "  operand slices     : {} over {} ports",
                parts.join(" / "),
                self.ports
            )?;
            for note in self.binding_notes() {
                writeln!(f, "  binding note       : {note}")?;
            }
        }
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
