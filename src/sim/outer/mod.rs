//! Broadcast outer-product matrix engine.
//!
//! The compute side issues one `rows × cols` outer product per cycle and keeps
//! each output tile in local accumulators. Unlike a systolic dataflow there is
//! no wavefront: issue slots are `ceil(M/rows) * ceil(N/cols) * K`, with only
//! the configured fixed MAC latency after the last issue. The off-chip side
//! uses the same Ramulator backend as the other implementation families.

use crate::config::{OuterProductConfig, SimConfig};
use crate::sim::memory::{Dram, ReadBuffer, WriteBuffer};
use crate::sim::Error;
use crate::stats::{OuterProductStats, Stats};
use crate::workload::Gemm;

const TAG_INPUT: u64 = 1;
const TAG_OUTPUT: u64 = u64::MAX;

fn div_ceil(a: u64, b: u64) -> u64 {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// Run one broadcast outer-product simulation.
pub(crate) fn simulate(
    cfg: &SimConfig,
    outer: &OuterProductConfig,
    gemm: Gemm,
) -> Result<Stats, Error> {
    let path = cfg
        .memory
        .dram_config
        .to_str()
        .ok_or_else(|| Error::Dram("dram_config path is not valid UTF-8".into()))?;
    cfg.validate().map_err(Error::Config)?;
    let channels = (cfg.memory.dram_channels > 0).then_some(cfg.memory.dram_channels);
    let mut dram = Dram::open(
        path,
        channels,
        cfg.memory.dram_interleave_bits,
        cfg.memory.dram_bind,
    )?;

    let row_tiles = outer.row_tiles(gemm.m);
    let col_tiles = outer.col_tiles(gemm.n);
    let tiles = row_tiles * col_tiles;
    let issues = outer.issue_cycles(gemm.m, gemm.n, gemm.k);

    let mut stats = Stats::new(
        gemm.m,
        gemm.n,
        gemm.k,
        outer.rows,
        outer.cols,
        "outer".to_string(),
    );
    stats.implementation = cfg.implementation.label(&cfg.memory);
    stats.element_format = cfg.memory.datapath.name();
    stats.scale_bytes = cfg.memory.scale_bytes(gemm.m, gemm.n, gemm.k);
    stats.peak_macs_per_cycle = outer.peak_macs_per_cycle();
    stats.folds = tiles as u64;
    stats.macs = gemm.macs();
    stats.ops = gemm.ops();
    stats.sram_banks = cfg.memory.sram.banks;
    stats.sram_bank_width_b = cfg.memory.sram.bank_width_b;
    stats.layout = cfg.memory.layout;
    stats.ports = cfg.memory.ports();
    stats.compute_cycles = outer.compute_cycles(gemm.m, gemm.n, gemm.k);

    let padded_macs = issues * outer.peak_macs_per_cycle() as u64;
    stats.mapping_efficiency = if padded_macs == 0 {
        0.0
    } else {
        stats.macs as f64 / padded_macs as f64
    };
    let active_cycles = stats.compute_cycles + 1;
    let peak = outer.peak_macs_per_cycle() as f64;
    stats.compute_utilization = if active_cycles == 0 || peak == 0.0 {
        0.0
    } else {
        stats.macs as f64 / (active_cycles as f64 * peak)
    };

    let widths = cfg.memory.widths();
    let operand_bytes = outer.tile_operand_bytes(gemm.k, widths.act, widths.weight);
    let result_bytes = outer.tile_result_bytes(widths.result);

    let mut read_buffer = ReadBuffer::default();
    let mut write_buffer = WriteBuffer::default();
    let mut stall = 0;
    let ratio = cfg.memory.mem_clock_ratio.max(1);
    for _ in 0..tiles {
        let issued = dram.issue_grouped(&[operand_bytes], false, TAG_INPUT)?;
        read_buffer.record(issued.requests, dram.tx_bytes());
        stall += issued.stall_cycles;
        if !cfg.double_buffer {
            stall += dram.wait(TAG_INPUT)?;
        }
    }
    let written = dram.issue_grouped(&[result_bytes * tiles as u64], true, TAG_OUTPUT)?;
    write_buffer.record(written.requests, dram.tx_bytes());
    stall += written.stall_cycles + dram.wait(TAG_OUTPUT)? + dram.flush()?;
    stats.stall_cycles = div_ceil(stall, ratio);

    stats.outer = Some(OuterProductStats {
        rows: outer.rows,
        cols: outer.cols,
        pipe_regs: outer.pipe_regs,
        row_tiles,
        col_tiles,
        issue_cycles: issues,
        activation_fanout: outer.activation_fanout(),
        weight_fanout: outer.weight_fanout(),
        activation_bus_bits: outer.activation_bus_bits(widths.act.bits),
        weight_bus_bits: outer.weight_bus_bits(widths.weight.bits),
        operand_bytes: operand_bytes * tiles as u64,
        result_bytes: result_bytes * tiles as u64,
    });

    dram.finalize();
    stats.dram_read_requests = read_buffer.requests;
    stats.dram_read_bytes = read_buffer.bytes;
    stats.dram_write_requests = write_buffer.requests;
    stats.dram_write_bytes = write_buffer.bytes;
    stats.dram_channels = dram.channels();
    stats.dram_interleave_bits = dram.interleave_bits();
    stats.dram_bind = dram.bind();
    stats.dram_channel_read_bytes = dram.channel_read_bytes().to_vec();
    stats.dram_channel_write_bytes = dram.channel_write_bytes().to_vec();
    stats.finalize(
        cfg.memory.bytes_per_cycle,
        dram.tck_ns(),
        cfg.memory.mem_clock_ratio,
    );
    Ok(stats)
}
