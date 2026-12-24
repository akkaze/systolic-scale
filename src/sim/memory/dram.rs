//! Ramulator-backed DRAM driver: request injection, ticking and completion
//! tracking. This is the only module that talks to `ramulator::Ramulator`.

use std::collections::HashMap;

use ramulator::Ramulator;

use super::dram_config::{self, ChannelMap};
use crate::config::DramBind;
use crate::sim::Error;

/// Address bits a slab may occupy. The arena multiplies a channel index by the
/// slab size, so an absurd `interleave_bits` would overflow before it could be
/// expressed in an `i64` byte address.
const MAX_SLAB_BITS: usize = 40;

/// Retries before a request is declared unacceptable by the queue.
const QUEUE_SPIN_LIMIT: u32 = 10_000_000;

/// Cycles a single tag may stay outstanding before the run is declared stuck.
const WAIT_LIMIT: u64 = 200_000_000;

/// Outcome of issuing a tile's worth of requests.
#[derive(Debug, Default)]
pub(crate) struct Issued {
    /// Requests accepted by the memory system.
    pub(crate) requests: u64,
    /// Cycles spent waiting for the request queue to accept a request.
    pub(crate) stall_cycles: u64,
}

/// Static slab binding: channel `c` owns the slab at `(period * n + c) * slab`,
/// so a slice placed for `c` keeps its channel no matter how far it runs. Only
/// the layout picks `c`; no address bit rotates a line between controllers.
pub(crate) struct Slabs {
    channels: usize,
    slab: i64,
    period: usize,
    cursor: Vec<i64>,
}

impl Slabs {
    fn new(channels: usize, slab: i64) -> Self {
        Self {
            channels: channels.max(1),
            slab: slab.max(1),
            period: 0,
            cursor: vec![0; channels.max(1)],
        }
    }

    /// Base address of `bytes` for `channel`, advancing to the next period when
    /// this channel's slab is full. Every channel jumps together, which keeps
    /// `(period * n + c)` a multiple of `n`.
    fn alloc(&mut self, channel: usize, bytes: i64) -> i64 {
        let channel = channel % self.channels;
        if self.cursor[channel] + bytes > self.slab {
            self.period += 1;
            self.cursor.iter_mut().for_each(|c| *c = 0);
        }
        let base =
            ((self.period * self.channels + channel) as i64) * self.slab + self.cursor[channel];
        self.cursor[channel] += bytes;
        base
    }
}

/// Cycle-accurate DRAM interface.
pub(crate) struct Dram {
    ram: Ramulator,
    tx_bytes: u64,
    map: ChannelMap,
    bind: DramBind,
    /// Slab arena, present only when the layout binds the channels.
    slabs: Option<Slabs>,
    /// Bytes routed to each channel, recomputed from the address bits.
    channel_reads: Vec<u64>,
    channel_writes: Vec<u64>,
    next_req: i32,
    /// Cursor of the contiguous allocator (interleaved binding).
    span_addr: i64,
    ticks: u64,
    pending: HashMap<i32, u64>,
    outstanding: HashMap<u64, u64>,
}

impl Dram {
    /// Load the YAML at `path`, overriding the channel count and interleave
    /// granularity when given, then instantiate Ramulator.
    pub(crate) fn open(
        path: &str,
        channels: Option<usize>,
        interleave_bits: Option<usize>,
        bind: DramBind,
    ) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Dram(format!("cannot read DRAM config `{path}`: {e}")))?;
        let (yaml, map) = dram_config::rewrite(&text, channels, interleave_bits)?;
        let ram = Ramulator::from_yaml(&yaml)
            .ok_or_else(|| Error::Dram(format!("failed to load DRAM config `{path}`")))?;
        let tx_bytes = ram.tx_bytes();
        if tx_bytes <= 0 {
            return Err(Error::Dram(
                "Ramulator reported an invalid transaction size".into(),
            ));
        }
        let tracked = map.channels.max(1);
        // One slab per channel: `interleave_bits` already sets how many
        // transactions a slab holds, so the arena is derived, not configured.
        let slab = tx_bytes as i64 * (1i64 << map.interleave_bits.min(MAX_SLAB_BITS));
        let slabs = matches!(bind, DramBind::Layout).then(|| Slabs::new(tracked, slab));
        Ok(Self {
            ram,
            tx_bytes: tx_bytes as u64,
            map,
            bind,
            slabs,
            channel_reads: vec![0; tracked],
            channel_writes: vec![0; tracked],
            next_req: 0,
            span_addr: 0,
            ticks: 0,
            pending: HashMap::new(),
            outstanding: HashMap::new(),
        })
    }

    /// How this instance binds requests to channels.
    pub(crate) fn bind(&self) -> DramBind {
        self.bind
    }

    /// Channel count of the instantiated memory system.
    pub(crate) fn channels(&self) -> usize {
        self.map.channels
    }

    pub(crate) fn interleave_bits(&self) -> usize {
        self.map.interleave_bits
    }

    /// Per-channel read bytes; empty when the mapper is not reproducible here.
    pub(crate) fn channel_read_bytes(&self) -> &[u64] {
        if self.map.cache_line {
            &self.channel_reads
        } else {
            &[]
        }
    }

    pub(crate) fn channel_write_bytes(&self) -> &[u64] {
        if self.map.cache_line {
            &self.channel_writes
        } else {
            &[]
        }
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
                if spins > QUEUE_SPIN_LIMIT {
                    return Err(Error::Dram(
                        "request queue never accepted the request".into(),
                    ));
                }
            }
            if self.map.cache_line {
                if let Some(ch) = self.map.channel_of(addr, self.tx_bytes) {
                    if is_write {
                        self.channel_writes[ch] += tx;
                    } else {
                        self.channel_reads[ch] += tx;
                    }
                }
            }
            self.next_req = self.next_req.wrapping_add(1);
            self.pending.insert(rid, tag);
            *self.outstanding.entry(tag).or_insert(0) += 1;
            issued.requests += 1;
        }
        Ok(issued)
    }

    /// Issue one span per layout group.
    ///
    /// `per_group[g]` is the byte count of group `g`; group `g` is pinned to
    /// channel `g % channels` and placed inside that channel's slab, so the
    /// layout decides the channel and no line ever rotates to a neighbour. A
    /// group larger than one slab is split into several spans that all stay in
    /// the same channel.
    pub(crate) fn issue_grouped(
        &mut self,
        per_group: &[u64],
        is_write: bool,
        tag: u64,
    ) -> Result<Issued, Error> {
        let mut total = Issued::default();
        if self.slabs.is_none() {
            let bytes: u64 = per_group.iter().sum();
            if bytes == 0 {
                return Ok(total);
            }
            return self.issue_span(bytes, is_write, tag);
        }
        let slab = self.slabs.as_ref().map(|s| s.slab).unwrap_or(0) as u64;
        let channels = self.map.channels.max(1);
        let tx = self.tx_bytes;
        for (group, &bytes) in per_group.iter().enumerate() {
            let channel = group % channels;
            let mut left = bytes;
            while left > 0 {
                let chunk = left.min(slab.max(tx));
                // Reserve whole transactions, inject only what the group owns.
                let span = chunk.div_ceil(tx) * tx;
                let base = self
                    .slabs
                    .as_mut()
                    .map(|s| s.alloc(channel, span as i64))
                    .unwrap_or(0);
                let issued = self.issue(base, chunk, is_write, tag)?;
                total.requests += issued.requests;
                total.stall_cycles += issued.stall_cycles;
                left -= chunk;
            }
        }
        Ok(total)
    }

    /// Issue one contiguous span, used when the address bits pick the channels.
    pub(crate) fn issue_span(
        &mut self,
        bytes: u64,
        is_write: bool,
        tag: u64,
    ) -> Result<Issued, Error> {
        let base = self.span_addr;
        self.span_addr += (bytes.div_ceil(self.tx_bytes) * self.tx_bytes) as i64;
        self.issue(base, bytes, is_write, tag)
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
            if stalls > WAIT_LIMIT {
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
            if cycles > WAIT_LIMIT {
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
