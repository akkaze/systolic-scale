//! Tile-level simulator that drives Ramulator 2.1 through its interactive
//! (cycle-by-cycle) interface — no memory traces are used.

use std::collections::HashMap;

use crate::config::SimConfig;
use crate::stats::Stats;
use crate::workload::Gemm;

use super::compute::{for_dataflow, AccMode, Compute, Dims};
use super::memory::{Dram, ReadBuffer, Scratchpad, WriteBuffer};
use super::tile::{encode, Tile, TAG_OUTPUT, TAG_PARTIAL};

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

fn div_ceil(a: usize, b: usize) -> usize {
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
    read_buffer: ReadBuffer,
    write_buffer: WriteBuffer,
    addr_of: HashMap<u64, i64>,
    next_addr: i64,
    /// Operand tiles currently pinned in the array, indexed `[A, B]`.
    pinned: [Option<u64>; 2],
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

        let stats = Stats {
            m: gemm.m,
            n: gemm.n,
            k: gemm.k,
            array_height: cfg.array.height,
            array_width: cfg.array.width,
            dataflow: cfg.array.dataflow.as_str().to_string(),
            tiles: 0,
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
            sram_hits: 0,
            sram_misses: 0,
            compute_utilization: 0.0,
            bandwidth_utilization: 0.0,
            achieved_gops: 0.0,
        };

        Ok(Self {
            scratchpad: Scratchpad::new((cfg.memory.sram_kb * 1024) as u64),
            policy: for_dataflow(cfg.array.dataflow),
            cfg,
            gemm,
            dram,
            read_buffer: ReadBuffer::default(),
            write_buffer: WriteBuffer::default(),
            addr_of: HashMap::new(),
            next_addr: 0,
            pinned: [None, None],
            stats,
        })
    }

    /// Run to completion and return the collected statistics.
    pub fn run(mut self) -> Result<Stats, Error> {
        let tiles = self.plan_tiles();
        self.stats.tiles = tiles.len() as u64;
        self.stats.macs = self.gemm.macs();
        self.stats.ops = self.gemm.ops();

        if tiles.is_empty() {
            self.stats.finalize(self.cfg.memory.bytes_per_cycle, self.dram.tck_ns());
            return Ok(self.stats);
        }

        if self.cfg.double_buffer {
            self.fetch(tiles[0])?;
            self.wait(tiles[0].id)?;
        }

        for (i, tile) in tiles.iter().enumerate() {
            let has_next = i + 1 < tiles.len();

            if self.cfg.double_buffer {
                if has_next {
                    self.fetch(tiles[i + 1])?;
                }
                self.compute(*tile);
                if has_next {
                    self.wait(tiles[i + 1].id)?;
                }
            } else {
                self.fetch(*tile)?;
                self.wait(tile.id)?;
                self.compute(*tile);
            }

            // Without output-stationary accumulation, partial sums have to
            // leave the array after every K block (read-modify-write).
            if !self.policy.output_stationary() {
                self.store_partial(*tile)?;
            }
        }

        if self.policy.output_stationary() {
            self.write_output()?;
            self.wait(TAG_OUTPUT)?;
        }
        self.dram.finalize();

        self.stats.dram_read_requests = self.read_buffer.requests;
        self.stats.dram_read_bytes = self.read_buffer.bytes;
        self.stats.dram_write_requests = self.write_buffer.requests;
        self.stats.dram_write_bytes = self.write_buffer.bytes;

        self.stats
            .finalize(self.cfg.memory.bytes_per_cycle, self.dram.tck_ns());
        Ok(self.stats)
    }

    /// Tiles per K block, bounded by the on-chip buffer.
    fn k_block(&self) -> usize {
        let sram = (self.cfg.memory.sram_kb * 1024) as u64;
        let elem = self.cfg.memory.elem_bytes;
        let per_k = self.policy.per_k_bytes(&self.cfg.array, elem);
        if per_k == 0 {
            return self.gemm.k.max(1);
        }
        // Output-stationary policies may reserve space for the accumulator.
        let acc = self.policy.accumulator_bytes(&self.cfg.array, elem);
        let budget = sram.saturating_sub(acc).max(per_k);
        let kb = (budget / per_k).max(1) as usize;
        kb.min(self.gemm.k.max(1))
    }

    fn plan_tiles(&self) -> Vec<Tile> {
        let h = self.cfg.array.height;
        let w = self.cfg.array.width;
        let kb = self.k_block();
        let m_tiles = div_ceil(self.gemm.m, h);
        let n_tiles = div_ceil(self.gemm.n, w);
        let k_tiles = div_ceil(self.gemm.k, kb);
        // The policy decides the loop order that keeps its stationary operand
        // resident (see `sim::compute`).
        let order = self.policy.order(Dims {
            m_tiles,
            n_tiles,
            k_tiles,
        });

        let mut tiles = Vec::with_capacity(order.len());
        for (mi, ni, kt) in order {
            let m0 = mi * h;
            let n0 = ni * w;
            let k0 = kt * kb;
            let m_len = h.min(self.gemm.m - m0);
            let n_len = w.min(self.gemm.n - n0);
            let k_len = kb.min(self.gemm.k - k0);
            tiles.push(Tile {
                id: encode(3, kt, (mi << 12) | ni),
                kt,
                m_len,
                n_len,
                k_len,
                a_key: encode(1, mi, kt),
                b_key: encode(2, kt, ni),
                c_key: encode(4, mi, ni),
            });
        }
        tiles
    }

    fn elem(&self) -> u64 {
        self.cfg.memory.elem_bytes as u64
    }

    /// Ensure both operands of `tile` are on chip, issuing DRAM reads on misses.
    ///
    /// Residency follows the dataflow:
    /// - `ws`   : activations cached, weights re-streamed for every tile
    /// - `os`   : both operands streamed, the accumulator stays on chip
    /// - `is`   : activations pinned across the `n` loop, weights cached
    /// - `ws-os`: weights pinned across the `m` loop, activations cached
    fn fetch(&mut self, tile: Tile) -> Result<(), Error> {
        let a_bytes = tile.m_len as u64 * tile.k_len as u64 * self.elem();
        let b_bytes = tile.k_len as u64 * tile.n_len as u64 * self.elem();

        let (a_mode, b_mode) = self.policy.acc_modes();
        let a_hit = self.operand_access(0, tile.a_key, a_bytes, a_mode);
        if a_hit {
            self.stats.sram_hits += 1;
        } else {
            self.stats.sram_misses += 1;
            let base = self.addr_for(tile.a_key, a_bytes);
            self.issue(base, a_bytes, false, tile.id)?;
        }

        let b_hit = self.operand_access(1, tile.b_key, b_bytes, b_mode);
        if b_hit {
            self.stats.sram_hits += 1;
        } else {
            self.stats.sram_misses += 1;
            let base = self.addr_for(tile.b_key, b_bytes);
            self.issue(base, b_bytes, false, tile.id)?;
        }
        Ok(())
    }

    /// Access one operand tile; `slot` is 0 for A and 1 for B so that both can
    /// be pinned simultaneously (WS-IS).
    fn operand_access(&mut self, slot: usize, key: u64, bytes: u64, mode: AccMode) -> bool {
        match mode {
            AccMode::Pinned => {
                let hit = self.pinned[slot] == Some(key);
                self.pinned[slot] = Some(key);
                hit
            }
            AccMode::Cached => self.scratchpad.access(key, bytes),
            AccMode::Streamed => false,
        }
    }

    /// Advance the array pipeline for one tile.
    fn compute(&mut self, tile: Tile) {
        let fill = (tile.m_len.saturating_sub(1) + tile.n_len.saturating_sub(1)) as u64;
        let cycles = (tile.k_len as u64 + fill) * self.cfg.memory.mem_clock_ratio;
        self.stats.compute_cycles += cycles;
        for _ in 0..cycles {
            self.tick();
        }
    }

    fn write_output(&mut self) -> Result<(), Error> {
        let bytes = self.gemm.m as u64 * self.gemm.n as u64 * self.elem();
        if bytes == 0 {
            return Ok(());
        }
        let base = self.addr_for(TAG_OUTPUT, bytes);
        self.issue(base, bytes, true, TAG_OUTPUT)
    }

    /// Write back one tile of partial sums (reading it first for `kt > 0`).
    fn store_partial(&mut self, tile: Tile) -> Result<(), Error> {
        let bytes = tile.m_len as u64 * tile.n_len as u64 * self.elem();
        if bytes == 0 {
            return Ok(());
        }
        let base = self.addr_for(tile.c_key, bytes);
        let tag = tile.id | TAG_PARTIAL;
        if tile.kt > 0 {
            self.issue(base, bytes, false, tag)?;
            self.wait(tag)?;
        }
        self.issue(base, bytes, true, tag)?;
        self.wait(tag)
    }

    fn addr_for(&mut self, key: u64, bytes: u64) -> i64 {
        if let Some(a) = self.addr_of.get(&key) {
            return *a;
        }
        let base = self.next_addr;
        let span = div_ceil(bytes as usize, 64) * 64;
        self.next_addr += span as i64;
        self.addr_of.insert(key, base);
        base
    }

    fn issue(&mut self, base: i64, bytes: u64, is_write: bool, tag: u64) -> Result<(), Error> {
        let issued = self.dram.issue(base, bytes, is_write, tag)?;
        self.stats.stall_cycles += issued.stall_cycles;
        let tx = self.dram.tx_bytes();
        if is_write {
            self.write_buffer.record(issued.requests, tx);
        } else {
            self.read_buffer.record(issued.requests, tx);
        }
        Ok(())
    }

    /// Block until every request tagged `tag` has completed, counting stalls.
    fn wait(&mut self, tag: u64) -> Result<(), Error> {
        let stalls = self.dram.wait(tag)?;
        self.stats.stall_cycles += stalls;
        Ok(())
    }

    fn tick(&mut self) {
        self.dram.tick();
    }
}
