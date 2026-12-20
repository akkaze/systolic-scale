//! Tile-level simulator that drives Ramulator 2.1 through its interactive
//! (cycle-by-cycle) interface — no memory traces are used.

use std::collections::HashMap;

use ramulator::Ramulator;

use crate::cache::LruBytes;
use crate::config::{Dataflow, SimConfig};
use crate::stats::Stats;
use crate::workload::Gemm;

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

/// Tag used for the final write-back of `C`.
const TAG_OUTPUT: u64 = u64::MAX;

#[derive(Debug, Clone, Copy)]
struct Tile {
    /// Tag identifying this tile's in-flight requests.
    id: u64,
    m_len: usize,
    n_len: usize,
    k_len: usize,
    /// Cache keys for the A and B operands.
    a_key: u64,
    b_key: u64,
}

fn encode(kind: u64, i: usize, j: usize) -> u64 {
    (kind << 48) | ((i as u64) << 24) | (j as u64)
}

/// How an operand tile reaches the array.
#[derive(Clone, Copy)]
enum AccMode {
    /// Held inside the array across an outer loop.
    Pinned,
    /// Cached in the on-chip buffer with LRU replacement.
    Cached,
    /// Re-read from DRAM for every tile.
    Streamed,
}

impl AccMode {
    /// `(A, B)` access modes for a dataflow.
    fn of(df: Dataflow) -> (AccMode, AccMode) {
        match df {
            // Weights are stationary only within one output tile.
            Dataflow::Ws => (AccMode::Cached, AccMode::Streamed),
            // Everything streams; the accumulator is what stays put.
            Dataflow::Os => (AccMode::Streamed, AccMode::Streamed),
            // Activations pinned across the N loop.
            Dataflow::Is => (AccMode::Pinned, AccMode::Cached),
            // Weights pinned across the M loop.
            Dataflow::WsOs => (AccMode::Cached, AccMode::Pinned),
        }
    }
}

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
    ram: Ramulator,
    tx_bytes: u64,
    cache: LruBytes,
    next_req: i32,
    ticks: u64,
    pending: HashMap<i32, u64>,
    outstanding: HashMap<u64, u64>,
    addr_of: HashMap<u64, i64>,
    next_addr: i64,
    /// Operand tile currently pinned in the array (IS: activations, WS-OS:
    /// weights).
    pinned_operand: Option<u64>,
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
        let ram = Ramulator::from_file(path)
            .ok_or_else(|| Error::Dram(format!("failed to load DRAM config `{path}`")))?;

        let tx_bytes = ram.tx_bytes();
        if tx_bytes <= 0 {
            return Err(Error::Dram("Ramulator reported an invalid transaction size".into()));
        }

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
            cache: LruBytes::new((cfg.memory.sram_kb * 1024) as u64),
            cfg,
            gemm,
            ram,
            tx_bytes: tx_bytes as u64,
            next_req: 0,
            ticks: 0,
            pending: HashMap::new(),
            outstanding: HashMap::new(),
            addr_of: HashMap::new(),
            next_addr: 0,
            pinned_operand: None,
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
            self.stats.finalize(self.cfg.memory.bytes_per_cycle, self.ram.tck_ns());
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
        }

        self.write_output()?;
        self.wait(TAG_OUTPUT)?;
        self.ram.finalize();

        self.stats
            .finalize(self.cfg.memory.bytes_per_cycle, self.ram.tck_ns());
        Ok(self.stats)
    }

    /// Tiles per K block, bounded by the on-chip buffer.
    fn k_block(&self) -> usize {
        let sram = (self.cfg.memory.sram_kb * 1024) as u64;
        let df = self.cfg.array.dataflow;
        let elem = self.cfg.memory.elem_bytes;
        let per_k = match df {
            // WS / WS-OS only keep activations in the buffer.
            Dataflow::Ws | Dataflow::WsOs => (self.cfg.array.height * elem) as u64,
            // IS pins activations in the array, so only weights use the buffer.
            Dataflow::Is => (self.cfg.array.width * elem) as u64,
            Dataflow::Os => ((self.cfg.array.height + self.cfg.array.width) * elem) as u64,
        };
        if per_k == 0 {
            return self.gemm.k.max(1);
        }
        let mut budget = sram;
        if df == Dataflow::Os {
            // Output-stationary keeps an accumulator tile on chip.
            let acc = (self.cfg.array.height * self.cfg.array.width * self.cfg.memory.elem_bytes) as u64;
            budget = budget.saturating_sub(acc).max(per_k);
        }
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
        let mut order = Vec::with_capacity(m_tiles * n_tiles * k_tiles);

        // Loop order keeps the stationary operand resident:
        //   WS / OS -> (k, n, m): B(k,n) reused across m
        //   IS      -> (k, m, n): A(m,k) reused across n
        //   WS-OS   -> (n, k, m): B(k,n) pinned in the array across m
        match self.cfg.array.dataflow {
            Dataflow::Is => {
                for kt in 0..k_tiles {
                    for mi in 0..m_tiles {
                        for ni in 0..n_tiles {
                            order.push((mi, ni, kt));
                        }
                    }
                }
            }
            Dataflow::WsOs => {
                for ni in 0..n_tiles {
                    for kt in 0..k_tiles {
                        for mi in 0..m_tiles {
                            order.push((mi, ni, kt));
                        }
                    }
                }
            }
            Dataflow::Ws | Dataflow::Os => {
                for kt in 0..k_tiles {
                    for ni in 0..n_tiles {
                        for mi in 0..m_tiles {
                            order.push((mi, ni, kt));
                        }
                    }
                }
            }
        }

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
                m_len,
                n_len,
                k_len,
                a_key: encode(1, mi, kt),
                b_key: encode(2, kt, ni),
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

        let a_hit = self.operand_access(tile.a_key, a_bytes, AccMode::of(self.cfg.array.dataflow).0);
        if a_hit {
            self.stats.sram_hits += 1;
        } else {
            self.stats.sram_misses += 1;
            let base = self.addr_for(tile.a_key, a_bytes);
            self.issue(base, a_bytes, false, tile.id)?;
        }

        let b_hit = self.operand_access(tile.b_key, b_bytes, AccMode::of(self.cfg.array.dataflow).1);
        if b_hit {
            self.stats.sram_hits += 1;
        } else {
            self.stats.sram_misses += 1;
            let base = self.addr_for(tile.b_key, b_bytes);
            self.issue(base, b_bytes, false, tile.id)?;
        }
        Ok(())
    }

    fn operand_access(&mut self, key: u64, bytes: u64, mode: AccMode) -> bool {
        match mode {
            AccMode::Pinned => {
                let hit = self.pinned_operand == Some(key);
                self.pinned_operand = Some(key);
                hit
            }
            AccMode::Cached => self.cache.access(key, bytes),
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
        let tx = self.tx_bytes;
        let requests = div_ceil(bytes as usize, tx as usize) as u64;
        for i in 0..requests {
            let addr = base + (i * tx) as i64;
            let rid = self.next_req;
            let mut spins = 0u32;
            while !self.ram.send(rid, addr, is_write, tx as i32) {
                self.tick();
                self.stats.stall_cycles += 1;
                spins += 1;
                if spins > 10_000_000 {
                    return Err(Error::Dram("request queue never accepted the request".into()));
                }
            }
            self.next_req = self.next_req.wrapping_add(1);
            self.pending.insert(rid, tag);
            *self.outstanding.entry(tag).or_insert(0) += 1;
            if is_write {
                self.stats.dram_write_requests += 1;
                self.stats.dram_write_bytes += tx;
            } else {
                self.stats.dram_read_requests += 1;
                self.stats.dram_read_bytes += tx;
            }
        }
        Ok(())
    }

    /// Block until every request tagged `tag` has completed, counting stalls.
    fn wait(&mut self, tag: u64) -> Result<(), Error> {
        let mut spins = 0u64;
        while self.outstanding.get(&tag).copied().unwrap_or(0) > 0 {
            self.ram.tick();
            self.ticks += 1;
            self.drain();
            self.stats.stall_cycles += 1;
            spins += 1;
            if spins > 200_000_000 {
                return Err(Error::Dram("requests never completed".into()));
            }
        }
        Ok(())
    }

    fn tick(&mut self) {
        self.ram.tick();
        self.ticks += 1;
        // Draining is comparatively expensive; sample it during long compute
        // stretches instead of on every cycle.
        if self.ticks % 8 == 0 && !self.pending.is_empty() {
            self.drain();
        }
    }

    fn drain(&mut self) {
        for rid in self.ram.take_completions() {
            if let Some(tag) = self.pending.remove(&rid) {
                if let Some(c) = self.outstanding.get_mut(&tag) {
                    *c = c.saturating_sub(1);
                }
            }
        }
    }
}
