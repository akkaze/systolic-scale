//! Ramulator-backed DRAM driver: request injection, ticking and completion
//! tracking. This is the only module that talks to `ramulator::Ramulator`.

use std::collections::HashMap;

use ramulator::Ramulator;

use crate::sim::Error;

/// Outcome of issuing a tile's worth of requests.
#[derive(Debug, Default)]
pub(crate) struct Issued {
    /// Requests accepted by the memory system.
    pub(crate) requests: u64,
    /// Cycles spent waiting for the request queue to accept a request.
    pub(crate) stall_cycles: u64,
}

/// Cycle-accurate DRAM interface.
pub(crate) struct Dram {
    ram: Ramulator,
    tx_bytes: u64,
    next_req: i32,
    ticks: u64,
    pending: HashMap<i32, u64>,
    outstanding: HashMap<u64, u64>,
}

impl Dram {
    pub(crate) fn open(path: &str) -> Result<Self, Error> {
        let ram = Ramulator::from_file(path)
            .ok_or_else(|| Error::Dram(format!("failed to load DRAM config `{path}`")))?;
        let tx_bytes = ram.tx_bytes();
        if tx_bytes <= 0 {
            return Err(Error::Dram("Ramulator reported an invalid transaction size".into()));
        }
        Ok(Self {
            ram,
            tx_bytes: tx_bytes as u64,
            next_req: 0,
            ticks: 0,
            pending: HashMap::new(),
            outstanding: HashMap::new(),
        })
    }

    pub(crate) fn tx_bytes(&self) -> u64 {
        self.tx_bytes
    }

    pub(crate) fn tck_ns(&self) -> f64 {
        self.ram.tck_ns()
    }

    pub(crate) fn finalize(&mut self) {
        self.ram.finalize();
    }

    /// Split `bytes` into transactions and inject them, ticking while the queue
    /// refuses a request.
    pub(crate) fn issue(
        &mut self,
        base: i64,
        bytes: u64,
        is_write: bool,
        tag: u64,
    ) -> Result<Issued, Error> {
        let tx = self.tx_bytes;
        let requests = bytes.div_ceil(tx);
        let mut issued = Issued::default();
        for i in 0..requests {
            let addr = base + (i * tx) as i64;
            let rid = self.next_req;
            let mut spins = 0u32;
            while !self.ram.send(rid, addr, is_write, tx as i32) {
                self.tick();
                issued.stall_cycles += 1;
                spins += 1;
                if spins > 10_000_000 {
                    return Err(Error::Dram("request queue never accepted the request".into()));
                }
            }
            self.next_req = self.next_req.wrapping_add(1);
            self.pending.insert(rid, tag);
            *self.outstanding.entry(tag).or_insert(0) += 1;
            issued.requests += 1;
        }
        Ok(issued)
    }

    /// Advance one cycle and sample completions.
    pub(crate) fn tick(&mut self) {
        self.ram.tick();
        self.ticks += 1;
        // Draining is comparatively expensive; sample it during long compute
        // stretches instead of on every cycle.
        if self.ticks % 8 == 0 && !self.pending.is_empty() {
            self.drain();
        }
    }

    /// Block until every request tagged `tag` has completed; returns the number
    /// of stalled cycles.
    pub(crate) fn wait(&mut self, tag: u64) -> Result<u64, Error> {
        let mut stalls = 0u64;
        while self.outstanding.get(&tag).copied().unwrap_or(0) > 0 {
            self.ram.tick();
            self.ticks += 1;
            self.drain();
            stalls += 1;
            if stalls > 200_000_000 {
                return Err(Error::Dram("requests never completed".into()));
            }
        }
        Ok(stalls)
    }

    /// Tick until every injected request has retired; returns the cycles spent.
    pub(crate) fn flush(&mut self) -> Result<u64, Error> {
        let mut cycles = 0u64;
        while !self.pending.is_empty() {
            self.ram.tick();
            self.ticks += 1;
            self.drain();
            cycles += 1;
            if cycles > 200_000_000 {
                return Err(Error::Dram("requests never completed".into()));
            }
        }
        Ok(cycles)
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
