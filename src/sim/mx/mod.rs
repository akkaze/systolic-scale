//! Microscaling (MX) tensor core: an analytic tile loop with the same
//! Ramulator-backed off-chip side as the systolic engine.
//!
//! The RTL (MXCore) walks a fixed loop nest: `M/Reuse` A-row tiles × `N/NPE`
//! B-column tiles, each accumulating `K*Reuse/(VectorSize*pack)` transport
//! beats through the output buffer. One beat retires `VectorSize × NPE` MACs,
//! so the loop nest is also the peak-throughput bound. Everything else — the
//! scratchpad's streaming bandwidth, the elastic pipeline fill and the DRAM
//! behind the scratchpad — is charged on top of that, and the calibration
//! against Verilator lives in `MxConfig::compute_cycles`.

use crate::config::{MxConfig, SimConfig};
use crate::sim::memory::{Dram, ReadBuffer, WriteBuffer};
use crate::sim::Error;
use crate::stats::{MxStats, Stats};
use crate::workload::Gemm;

/// Tag of the operand reads of one output tile.
const TAG_INPUT: u64 = 1;

/// Tag of the final write-back of `C`.
const TAG_OUTPUT: u64 = u64::MAX;

fn div_ceil(a: u64, b: u64) -> u64 {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// Run one MX tensor-core simulation.
pub(crate) fn simulate(cfg: &SimConfig, mx: &MxConfig, gemm: Gemm) -> Result<Stats, Error> {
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

    let tiles = mx.row_tiles(gemm.m) * mx.col_tiles(gemm.n);
    // The operand format and its block size are datapath / memory knobs, so the
    // tile loop reads its wire widths from there just like any other family.
    let widths = cfg.memory.widths();
    let per_tile_beats = mx.iterations_per_tile(gemm.k, widths.act) as u64;
    let beats = tiles as u64 * per_tile_beats;

    let mut stats = Stats::new(
        gemm.m,
        gemm.n,
        gemm.k,
        mx.vector_size,
        mx.npe,
        "mxcore".to_string(),
    );
    stats.implementation = cfg.implementation.label(&cfg.memory);
    stats.element_format = cfg.memory.datapath.name();
    stats.scale_bytes = cfg.memory.scale_bytes(gemm.m, gemm.n, gemm.k);
    stats.peak_macs_per_cycle = mx.peak_macs_per_cycle(widths.act);
    stats.folds = mx.inner_tiles(gemm.k) as u64;
    stats.macs = gemm.macs();
    stats.ops = gemm.ops();
    stats.sram_banks = cfg.memory.sram.banks;
    stats.sram_bank_width_b = cfg.memory.sram.bank_width_b;
    stats.layout = cfg.memory.layout;
    stats.ports = cfg.memory.ports();
    stats.compute_cycles = mx.compute_cycles(gemm.m, gemm.n, gemm.k, widths.act);

    // A beat retires `peak` MACs (already including the packed-format factor),
    // so the padded MAC count is just beats times peak.
    let padded_macs = beats * mx.peak_macs_per_cycle(widths.act) as u64;
    stats.mapping_efficiency = if padded_macs == 0 {
        0.0
    } else {
        stats.macs as f64 / padded_macs as f64
    };
    let active_cycles = stats.compute_cycles + 1;
    let peak = mx.peak_macs_per_cycle(widths.act) as f64;
    stats.compute_utilization = if active_cycles == 0 || peak == 0.0 {
        0.0
    } else {
        stats.macs as f64 / (active_cycles as f64 * peak)
    };

    // Per-tile streaming through the scratchpad. The array stalls when one
    // tile's stream takes longer than the tile's compute, which is the only
    // bandwidth limit the tile loop does not already hide.
    let operand_bytes = mx.tile_operand_bytes(gemm.k, widths.act, widths.weight);
    let result_bytes = mx.tile_result_bytes(widths.result);
    let stream_per_tile = mx.stream_cycles(operand_bytes + result_bytes);
    let compute_per_tile = per_tile_beats + mx.pipe_regs.max(1) as u64;
    let stream_stall = tiles as u64 * stream_per_tile.saturating_sub(compute_per_tile);

    let mut read_buffer = ReadBuffer::default();
    let mut write_buffer = WriteBuffer::default();
    let mut stall = stream_stall;

    // One read per output tile: the A rows and B columns it consumes. With
    // double buffering the fetch of the next tile overlaps the current one, so
    // only the queue-injection cost is charged; without it the wait is too.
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

    stats.mx = Some(MxStats {
        vector_size: mx.vector_size,
        npe: mx.npe,
        reuse: mx.reuse,
        pipe_regs: mx.pipe_regs,
        format: cfg.memory.datapath.act().name().to_string(),
        block_size: if widths.act.scaled() {
            cfg.memory.block_size
        } else {
            0
        },
        quantize: widths.result.scaled(),
        row_tiles: mx.row_tiles(gemm.m),
        col_tiles: mx.col_tiles(gemm.n),
        iterations: beats,
        stream_cycles: tiles as u64 * stream_per_tile,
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
