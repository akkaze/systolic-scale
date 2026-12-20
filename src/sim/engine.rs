//! Demand-driven simulator: one demand-matrix row per array cycle, with the
//! off-chip side served by Ramulator 2.1.
//!
//! The array itself is analytic (SCALE-Sim style): the three demand matrices
//! say which operand element each port needs on which cycle. An element that is
//! already in the on-chip buffer costs nothing extra; a miss turns into a DRAM
//! read. Operands a dataflow keeps resident in the array bypass the buffer
//! entirely and are fetched once.

use std::collections::HashSet;

use crate::config::SimConfig;
use crate::stats::Stats;
use crate::workload::Gemm;

use super::compute::{for_dataflow, Compute};
use super::memory::{Dram, ReadBuffer, Scratchpad, WriteBuffer};
use super::operands::Operands;
use super::schedule::BUBBLE;

/// Tag of the final write-back of `C`.
const TAG_OUTPUT: u64 = u64::MAX;

/// Errors raised while running a simulation.
#[derive(Debug)]
pub enum Error {
    /// The Ramulator config could not be loaded or a request was rejected
    /// indefinitely.
    Dram(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Dram(m) => write!(f, "DRAM error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

fn div_ceil(a: u64, b: u64) -> u64 {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// A DRAM-backed systolic-array simulator.
pub struct Simulator {
    cfg: SimConfig,
    gemm: Gemm,
    /// Dataflow scheduling policy (one module per dataflow).
    policy: &'static dyn Compute,
    dram: Dram,
    scratchpad: Scratchpad,
    /// Cache lines resident in the array (pinned operands).
    pinned: HashSet<u64>,
    /// Output elements produced so far, written back once at the end.
    written: HashSet<i64>,
    next_addr: i64,
    read_buffer: ReadBuffer,
    write_buffer: WriteBuffer,
    stats: Stats,
}

impl Simulator {
    /// Build a simulator. The DRAM configuration is loaded from
    /// `cfg.memory.dram_config`.
    pub fn new(cfg: SimConfig, gemm: Gemm) -> Result<Self, Error> {
        let path = cfg
            .memory
            .dram_config
            .to_str()
            .ok_or_else(|| Error::Dram("dram_config path is not valid UTF-8".into()))?;
        let dram = Dram::open(path)?;

        let stats = Stats::new(
            gemm.m,
            gemm.n,
            gemm.k,
            cfg.array.height,
            cfg.array.width,
            cfg.array.dataflow.as_str().to_string(),
        );

        Ok(Self {
            scratchpad: Scratchpad::new((cfg.memory.sram_kb * 1024) as u64),
            policy: for_dataflow(cfg.array.dataflow),
            cfg,
            gemm,
            dram,
            pinned: HashSet::new(),
            written: HashSet::new(),
            next_addr: 0,
            read_buffer: ReadBuffer::default(),
            write_buffer: WriteBuffer::default(),
            stats,
        })
    }

    /// Run to completion and return the collected statistics.
    pub fn run(mut self) -> Result<Stats, Error> {
        let operands = Operands::gemm(self.gemm.m, self.gemm.n, self.gemm.k);
        let schedule = self.policy.schedule(&operands, &self.cfg.array);
        let residency = self.policy.residency();
        let rows = schedule.rows();

        self.stats.folds = schedule.folds as u64;
        self.stats.macs = self.gemm.macs();
        self.stats.ops = self.gemm.ops();
        self.stats.sram_ifmap_reads = schedule.ifmap_reads;
        self.stats.sram_filter_reads = schedule.filter_reads;
        self.stats.sram_ofmap_writes = schedule.ofmap_writes;
        self.stats.mapping_efficiency = schedule.mapping_eff;
        self.stats.compute_utilization = schedule.compute_util;

        if rows == 0 {
            return Ok(self.finish());
        }

        let elem = self.cfg.memory.elem_bytes as u64;
        let line = self.dram.tx_bytes();
        let ratio = self.cfg.memory.mem_clock_ratio.max(1);
        // SCALE-Sim reports the 0-based index of the last cycle.
        self.stats.compute_cycles = (rows - 1) as u64;

        for row in 0..rows {
            let tag = row as u64;
            let mut missing_lines = 0u64;

            for &id in schedule.ifmap.row(row).iter() {
                if id != BUBBLE && self.touch(id, elem, line, residency.ifmap) {
                    missing_lines += 1;
                }
            }
            for &id in schedule.filter.row(row).iter() {
                if id != BUBBLE && self.touch(id, elem, line, residency.filter) {
                    missing_lines += 1;
                }
            }
            for &id in schedule.ofmap.row(row).iter() {
                if id == BUBBLE {
                    continue;
                }
                if !residency.ofmap {
                    // Partial sums live in the scratchpad and compete for space.
                    let l = (id as u64 * elem) / line;
                    self.scratchpad.access(l, line);
                }
                self.written.insert(id);
            }

            let mut stall = 0u64;
            if missing_lines > 0 {
                stall += self.read(missing_lines * line, tag)?;
            }
            if !self.cfg.double_buffer {
                stall += self.dram.wait(tag)?;
            }
            self.stats.stall_cycles += div_ceil(stall, ratio);

            for _ in 0..ratio {
                self.dram.tick();
            }
        }

        // Let the last requests retire, then write the output back once.
        let drained = self.dram.flush()?;
        self.stats.stall_cycles += div_ceil(drained, ratio);
        self.write_output()?;

        Ok(self.finish())
    }

    /// Account for the DRAM side and fill in the derived metrics.
    fn finish(mut self) -> Stats {
        self.dram.finalize();

        self.stats.dram_read_requests = self.read_buffer.requests;
        self.stats.dram_read_bytes = self.read_buffer.bytes;
        self.stats.dram_write_requests = self.write_buffer.requests;
        self.stats.dram_write_bytes = self.write_buffer.bytes;
        self.stats.sram_hits = self.scratchpad.hits;
        self.stats.sram_misses = self.scratchpad.misses;

        self.stats.finalize(
            self.cfg.memory.bytes_per_cycle,
            self.dram.tck_ns(),
            self.cfg.memory.mem_clock_ratio,
        );
        self.stats
    }

    /// Access one operand element; returns `true` when its cache line has to
    /// come from DRAM.
    fn touch(&mut self, id: i64, elem: u64, line: u64, pinned: bool) -> bool {
        let cached = (id as u64 * elem) / line;
        if pinned {
            // The element stays in the array, so its line is fetched only once.
            self.pinned.insert(cached)
        } else {
            !self.scratchpad.access(cached, line)
        }
    }

    /// Issue one bulk DRAM read and return the cycles spent queueing.
    fn read(&mut self, bytes: u64, tag: u64) -> Result<u64, Error> {
        let base = self.alloc(bytes);
        let issued = self.dram.issue(base, bytes, false, tag)?;
        self.read_buffer.record(issued.requests, self.dram.tx_bytes());
        Ok(issued.stall_cycles)
    }

    /// Write the accumulated output once, at the end of the layer.
    fn write_output(&mut self) -> Result<(), Error> {
        let bytes = self.written.len() as u64 * self.cfg.memory.elem_bytes as u64;
        if bytes == 0 {
            return Ok(());
        }
        let base = self.alloc(bytes);
        let issued = self.dram.issue(base, bytes, true, TAG_OUTPUT)?;
        self.write_buffer.record(issued.requests, self.dram.tx_bytes());
        let mut stall = issued.stall_cycles + self.dram.wait(TAG_OUTPUT)?;
        stall += self.dram.flush()?;
        self.stats.stall_cycles += div_ceil(stall, self.cfg.memory.mem_clock_ratio.max(1));
        Ok(())
    }

    /// Reserve a cache-line aligned span and return its base address.
    fn alloc(&mut self, bytes: u64) -> i64 {
        let base = self.next_addr;
        let span = div_ceil(bytes, 64) * 64;
        self.next_addr += span as i64;
        base
    }
}
