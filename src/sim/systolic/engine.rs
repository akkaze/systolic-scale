//! Demand-driven simulator: one demand-matrix row per array cycle, with the
//! off-chip side served by Ramulator 2.1.
//!
//! The array itself is analytic (SCALE-Sim style): the three demand matrices
//! say which operand element each port needs on which cycle. An element that is
//! already in the on-chip buffer costs nothing extra; a miss turns into a DRAM
//! read. Operands a dataflow keeps resident in the array bypass the buffer
//! entirely and are fetched once.
//!
//! Two independent parallelism knobs sit on top of that:
//!
//! * the on-chip buffer can be split into logical channels (banks), which turns
//!   one array cycle's access set into a cycle count when they collide;
//! * the GEMM can be split over several clusters, which replicates whichever
//!   operand the split axis forces every cluster to re-read.
//!
//! The hardware is built once ([`Simulator::new`]) and then runs any number of
//! GEMMs ([`Simulator::run_gemm`]). That is what makes a batched GEMV cheap:
//! the buffer, the pinned lines and the DRAM backend survive between batches,
//! so a weight tile a batch loaded is still there for the next one.

use std::collections::{HashMap, HashSet};

use crate::config::{
    ArrayConfig, ElemWidth, GroupBalance, Layouts, OperandWidths, Reduction, SimConfig, SplitAxis,
    TensorLayout,
};
use crate::sim::Error;
use crate::stats::Stats;
use crate::workload::{BatchedGemm, Gemm};

use super::cluster::Clustering;
use super::compute::schedule_for;
use super::operands::{Bases, Operands};
use super::schedule::BUBBLE;
use crate::sim::memory::{
    conversion_bytes, group_count, group_of, permuted_id, Dram, ReadBuffer, Sram, WriteBuffer,
};

/// Tag of the final write-back of `C`.
const TAG_OUTPUT: u64 = u64::MAX;

/// Tag of the partial-sum reduction a split-K run has to perform.
const TAG_REDUCE: u64 = u64::MAX - 1;

fn div_ceil(a: u64, b: u64) -> u64 {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// Counters the engine keeps across GEMMs, sampled before a batch so that the
/// per-batch report shows only that batch's share.
struct Snapshot {
    hits: u64,
    misses: u64,
    conflicted_rows: u64,
    channel_read_bytes: Vec<u64>,
    channel_write_bytes: Vec<u64>,
}

impl Snapshot {
    fn of(sim: &Simulator) -> Self {
        Self {
            hits: sim.sram.hits(),
            misses: sim.sram.misses(),
            conflicted_rows: sim.sram.conflicted_rows,
            channel_read_bytes: sim.dram.channel_read_bytes().to_vec(),
            channel_write_bytes: sim.dram.channel_write_bytes().to_vec(),
        }
    }
}

/// A DRAM-backed systolic-array simulator.
pub struct Simulator {
    cfg: SimConfig,
    /// The systolic sub-variant this run describes (geometry + dataflow).
    array: ArrayConfig,
    /// One cluster's slice of the problem.
    clustering: Clustering,
    dram: Dram,
    sram: Sram,
    layouts: Layouts,
    /// Cache lines resident in the array (pinned operands).
    pinned: HashSet<u64>,
    /// Output elements produced so far, written back once at the end.
    written: HashSet<i64>,
    read_buffer: ReadBuffer,
    write_buffer: WriteBuffer,
}

impl Simulator {
    /// Build a simulator. The DRAM configuration is loaded from
    /// `cfg.memory.dram_config`.
    ///
    /// The result holds hardware only: it can run one GEMM or a whole batch of
    /// them without being rebuilt.
    pub fn new(cfg: SimConfig) -> Result<Self, Error> {
        let path = cfg
            .memory
            .dram_config
            .to_str()
            .ok_or_else(|| Error::Dram("dram_config path is not valid UTF-8".into()))?;
        cfg.validate().map_err(Error::Config)?;
        let array = cfg
            .implementation
            .systolic()
            .ok_or_else(|| Error::Config("the systolic engine needs a systolic array".into()))?
            .clone();
        let channels = (cfg.memory.dram_channels > 0).then_some(cfg.memory.dram_channels);
        // Layout binding derives the interleave shift so that one slab holds a
        // whole row-level segment: the layout, not the address bits, then picks
        // the channel of every slice.
        let longest_side = array.height.max(array.width).max(1);
        let bits = cfg
            .memory
            .dram_bind
            .slab_bits(longest_side)
            .or(cfg.memory.dram_interleave_bits);
        let dram = Dram::open(path, channels, bits, cfg.memory.dram_bind)?;

        Ok(Self {
            sram: Sram::new((cfg.memory.sram_kb * 1024) as u64, cfg.memory.sram),
            clustering: Clustering::new(array.clusters, array.split),
            layouts: cfg.memory.layout,
            cfg,
            array,
            dram,
            pinned: HashSet::new(),
            written: HashSet::new(),
            read_buffer: ReadBuffer::default(),
            write_buffer: WriteBuffer::default(),
        })
    }

    /// Run one GEMM to completion and return its statistics.
    pub fn run(mut self, gemm: Gemm) -> Result<Stats, Error> {
        self.run_gemm(gemm, Bases::dense(gemm), true)
    }

    /// Run every batch of a batched GEMV, one [`Stats`] per batch.
    ///
    /// The engine is not rebuilt in between: the on-chip buffer, the pinned
    /// lines and the DRAM backend carry over, so whatever a batch left resident
    /// is still resident for the next one. Only the per-GEMM bookkeeping (the
    /// output set, the traffic counters, the bank peak) restarts.
    pub fn run_batch(&mut self, batch: &BatchedGemm) -> Result<Vec<Stats>, Error> {
        let mut results = Vec::with_capacity(batch.batches);
        for index in 0..batch.batches {
            let bases = Bases::batch(index, batch);
            results.push(self.run_gemm(batch.gemm, bases, batch.share_weights)?);
        }
        Ok(results)
    }

    /// Run one GEMM whose operands live in the given element-id windows.
    ///
    /// `share_weights` says whether the filter window is the same as in the
    /// previous GEMM. When it is not, the lines pinned in the array are dropped:
    /// they belong to the old weights and cannot be reused.
    fn run_gemm(&mut self, gemm: Gemm, bases: Bases, share_weights: bool) -> Result<Stats, Error> {
        if !share_weights {
            self.pinned.clear();
        }
        self.written.clear();
        self.read_buffer = ReadBuffer::default();
        self.write_buffer = WriteBuffer::default();
        self.sram.reset_peak();
        let snapshot = Snapshot::of(self);

        let mut stats = Stats::new(
            gemm.m,
            gemm.n,
            gemm.k,
            self.array.height,
            self.array.width,
            self.array.dataflow.to_string(),
        );
        stats.implementation = self.cfg.implementation.label(&self.cfg.memory);
        stats.element_format = self.cfg.memory.datapath.name();
        stats.scale_bytes = self.cfg.memory.scale_bytes(gemm.m, gemm.n, gemm.k);
        stats.peak_macs_per_cycle = self.array.peak_macs_per_cycle();
        stats.clusters = self.array.clusters.max(1);
        stats.split = self.array.split.as_str().to_string();
        stats.sram_banks = self.cfg.memory.sram.banks;
        stats.sram_bank_width_b = self.cfg.memory.sram.bank_width_b;
        stats.layout = self.cfg.memory.layout;
        stats.ports = self.cfg.memory.ports();

        // One cluster's slice of the problem drives the schedule; the DRAM side
        // is charged with the aggregate traffic of all clusters.
        let sub = self.clustering.sub_gemm(gemm);
        let (a_mult, b_mult) = self.clustering.replication();

        let operands = Operands::with_bases(sub.m, sub.n, sub.k, bases);
        let base_ifmap = bases.ifmap;
        let base_filter = bases.filter;
        let base_ofmap = bases.ofmap;
        let dataflow = self.array.dataflow;
        let schedule = schedule_for(dataflow.skeleton, &operands, &self.array);
        let residency = dataflow.resident;
        let rows = schedule.rows();

        stats.folds = schedule.folds as u64;
        stats.macs = gemm.macs();
        stats.ops = gemm.ops();
        stats.sram_ifmap_reads = schedule.ifmap_reads;
        stats.sram_filter_reads = schedule.filter_reads;
        stats.sram_ofmap_writes = schedule.ofmap_writes;
        stats.mapping_efficiency = schedule.mapping_eff;
        stats.compute_utilization = schedule.compute_util;

        let widths = self.cfg.memory.widths();
        let act_bits = widths.act.bits as u64;
        let weight_bits = widths.weight.bits as u64;
        let line = self.dram.tx_bytes();
        let line_bits = line * 8;
        let ratio = self.cfg.memory.mem_clock_ratio.max(1);

        // Each operand tiles at its own width: an explicit lane count splits one
        // array cycle's demand for that operand into that many slices, otherwise
        // tau = 0 derives the width so that tau * elem_bits fills one bank word.
        // The demand matrices fix the per-cycle demand: H ifmap elements, W
        // filter and W ofmap elements.
        let ifmap_shape = (sub.m, sub.k);
        let filter_shape = (sub.k, sub.n);
        let ofmap_shape = (sub.m, sub.n);
        let bank_w = self.cfg.memory.sram.bank_width_b;
        let lanes = self.cfg.memory.lanes;
        // Tin / Tout: how much one cycle demands of each operand. Activations
        // enter along the array rows (Tin), weights and partial sums along the
        // columns (Tout), so the reduction axis is sharded into ceil(K / Tin)
        // serial folds.
        let cycle_act = self.array.tin().min(sub.k);
        let cycle_w = self.array.tout().min(sub.n);
        let cycle_acc = self.array.tout().min(sub.n);
        let layouts = self.layouts;
        let tau_act = layouts
            .ifmap
            .tau_for_lanes(cycle_act, lanes.act, act_bits, bank_w);
        let tau_w = layouts
            .filter
            .tau_for_lanes(cycle_w, lanes.weight, weight_bits, bank_w);
        let tau_acc =
            layouts
                .ofmap
                .tau_for_lanes(cycle_acc, lanes.acc, widths.result.bits as u64, bank_w);

        // Any non-contiguous layout needs one conversion pass over the tensor
        // set before the first operator runs; the contiguous layout needs none.
        self.account_layout_conversion(gemm, &mut stats, widths);

        // SCALE-Sim reports the 0-based index of the last cycle.
        stats.compute_cycles = rows.saturating_sub(1) as u64;
        if rows == 0 {
            return Ok(self.finish(stats, snapshot));
        }

        // Streamed write-back: scan which row updates each output cache line
        // last. Rows are visited in order, so overwriting the entry yields the
        // maximum. Once that row has computed, the line holds its final value
        // and can leave for DRAM while later rows keep computing.
        let mut wb_last: HashMap<u64, u64> = HashMap::new();
        if self.cfg.stream_writeback {
            for r in 0..rows {
                for &id in schedule.ofmap.row(r).iter() {
                    if id != BUBBLE {
                        let (l, _) = Self::ofmap_line(
                            layouts.ofmap,
                            id,
                            base_ofmap,
                            ofmap_shape,
                            widths.result,
                            line_bits,
                            tau_acc,
                        );
                        wb_last.insert(l, r as u64);
                    }
                }
            }
        }

        // One bin per layout group. Under layout binding each bin becomes the
        // request stream of a single controller; under interleaving the bins are
        // summed back into one contiguous span.
        let groups_ifmap = group_count(layouts.ifmap, ifmap_shape.0, ifmap_shape.1, tau_act);
        let groups_filter = group_count(layouts.filter, filter_shape.0, filter_shape.1, tau_w);
        let groups_ofmap = group_count(layouts.ofmap, ofmap_shape.0, ofmap_shape.1, tau_acc);
        // Slices spread over the transfer streams; a DRAM channel and an SRAM
        // bank x port pair count the same here.
        let ports = self.cfg.memory.ports().max(1);
        stats.layout_groups = vec![
            GroupBalance::new(groups_ifmap, cycle_act.div_ceil(tau_act), ports),
            GroupBalance::new(groups_filter, cycle_w.div_ceil(tau_w), ports),
            GroupBalance::new(groups_ofmap, cycle_acc.div_ceil(tau_acc), ports),
        ];
        let mut miss_ifmap = vec![0u64; groups_ifmap];
        let mut miss_filter = vec![0u64; groups_filter];
        let mut wb_groups = vec![0u64; groups_ofmap];

        for row in 0..rows {
            let tag = row as u64;
            miss_ifmap.iter_mut().for_each(|n| *n = 0);
            miss_filter.iter_mut().for_each(|n| *n = 0);
            let mut row_addrs: Vec<u64> = Vec::with_capacity(self.array.height + self.array.width);

            for &id in schedule.ifmap.row(row).iter() {
                if id == BUBBLE {
                    continue;
                }
                if let Some(g) = self.touch(
                    layouts.ifmap,
                    id,
                    base_ifmap,
                    ifmap_shape,
                    widths.act,
                    line_bits,
                    tau_act,
                    residency.ifmap,
                    &mut row_addrs,
                ) {
                    miss_ifmap[g] += 1;
                }
            }
            for &id in schedule.filter.row(row).iter() {
                if id == BUBBLE {
                    continue;
                }
                if let Some(g) = self.touch(
                    layouts.filter,
                    id,
                    base_filter,
                    filter_shape,
                    widths.weight,
                    line_bits,
                    tau_w,
                    residency.filter,
                    &mut row_addrs,
                ) {
                    miss_filter[g] += 1;
                }
            }
            let mut wb_due: Vec<(u64, usize)> = Vec::new();
            for &id in schedule.ofmap.row(row).iter() {
                if id == BUBBLE {
                    continue;
                }
                let (l, addr) = Self::ofmap_line(
                    layouts.ofmap,
                    id,
                    base_ofmap,
                    ofmap_shape,
                    widths.result,
                    line_bits,
                    tau_acc,
                );
                if !residency.ofmap {
                    // Partial sums live in the buffer: they compete for space
                    // and for bank ports, exactly like the input reads.
                    self.sram.access(l, line);
                    row_addrs.push(addr);
                }
                self.written.insert(id);
                if self.cfg.stream_writeback && wb_last.get(&l).copied() == Some(row as u64) {
                    let g = group_of(
                        layouts.ofmap,
                        ofmap_shape.0,
                        ofmap_shape.1,
                        (id - base_ofmap) as u64,
                        tau_acc,
                    );
                    wb_due.push((l, g));
                }
            }

            // On-chip side: banks may stretch this array cycle.
            let bank_cycles = self.sram.row_cycle(&row_addrs);
            stats.sram_cycles += bank_cycles.saturating_sub(1);

            // Off-chip side: every cluster re-reads whatever its axis replicated.
            let mut stall = 0u64;
            for _ in 0..a_mult {
                stall += self.read_groups(&miss_ifmap, tag)?;
            }
            for _ in 0..b_mult {
                stall += self.read_groups(&miss_filter, tag)?;
            }

            // Output lines whose final value is ready leave now, grouped by the
            // segment they belong to, exactly like the reads.
            if !wb_due.is_empty() {
                wb_due.sort_unstable();
                wb_due.dedup_by_key(|&mut (l, _)| l);
                wb_groups.iter_mut().for_each(|n| *n = 0);
                for &(_, g) in &wb_due {
                    wb_groups[g] += line;
                }
                let issued = self.dram.issue_grouped(&wb_groups, true, TAG_OUTPUT)?;
                self.write_buffer
                    .record(issued.requests, self.dram.tx_bytes());
                stall += issued.stall_cycles;
            }
            if !self.cfg.double_buffer {
                stall += self.dram.wait(tag)?;
                if self.cfg.stream_writeback {
                    stall += self.dram.wait(TAG_OUTPUT)?;
                }
            }
            stats.stall_cycles += div_ceil(stall, ratio);

            for _ in 0..ratio {
                self.dram.tick();
            }
        }

        // Let the last requests retire, then write the output back once.
        let drained = self.dram.flush()?;
        stats.stall_cycles += div_ceil(drained, ratio);
        self.reduce_partials(gemm, &mut stats)?;
        if !self.cfg.stream_writeback {
            self.write_output(base_ofmap, ofmap_shape, tau_acc, &mut stats)?;
        }

        Ok(self.finish(stats, snapshot))
    }

    /// Split-K leaves one partial `C` per cluster: charge the meeting point.
    ///
    /// An on-chip tree is only free of DRAM traffic when the partials actually
    /// fit next to the result; otherwise the pieces have to go through memory,
    /// which is what the model charges by default.
    fn reduce_partials(&mut self, gemm: Gemm, stats: &mut Stats) -> Result<(), Error> {
        if self.clustering.split != SplitAxis::K || self.clustering.clusters < 2 {
            return Ok(());
        }
        let clusters = self.clustering.clusters;
        let widths = self.cfg.memory.widths();
        let elems = gemm.m as u64 * gemm.n as u64;
        // Whole bytes, rounded up: a sub-byte accumulator still needs its last
        // byte, and truncating would understate what has to be resident.
        let partial_bytes = widths.acc.bytes(elems);
        if partial_bytes == 0 {
            return Ok(());
        }

        stats.reduction = self.cfg.memory.reduction;
        if let Reduction::Tree { .. } = self.cfg.memory.reduction {
            // Every partial plus the result has to be resident at once.
            let need = partial_bytes * (clusters as u64 + 1);
            let capacity = (self.cfg.memory.sram_kb * 1024) as u64;
            if need <= capacity {
                // The merge unit is shared: `trees` units of `fanin` inputs sit
                // at the boundary and every partial streams in. The cost is the
                // ladder of tree operations per element, level by level, so a
                // wider fan-in trades operations for port width and the later
                // levels are cheaper than the first (they see fewer partials).
                let reduction = self.cfg.memory.reduction;
                let trees = reduction.trees().unwrap_or(1);
                let ladder = reduction.ladder(clusters);
                stats.reduction_cycles = reduction.merge_cycles(clusters, elems);
                stats.reduction_note = format!(
                    "{clusters} partials meet at {trees} x {}-input tree(s): {} level(s), {} tree ops per element",
                    reduction.fanin().unwrap_or(2),
                    ladder.len(),
                    ladder.iter().sum::<usize>()
                );
                return Ok(());
            }
            stats.reduction = Reduction::Dram;
            stats.reduction_note = format!(
                "on-chip tree needs {} KiB for {clusters} partials, buffer holds {} KiB",
                need.div_ceil(1024),
                capacity / 1024
            );
        }

        let ratio = self.cfg.memory.mem_clock_ratio.max(1);

        // One partial per cluster: with layout binding each cluster's copy lands
        // in its own controller instead of rotating through all of them.
        let per_cluster = vec![partial_bytes; clusters];
        let written = self.dram.issue_grouped(&per_cluster, true, TAG_OUTPUT)?;
        self.write_buffer
            .record(written.requests, self.dram.tx_bytes());

        let read = self.dram.issue_grouped(&per_cluster, false, TAG_REDUCE)?;
        self.read_buffer.record(read.requests, self.dram.tx_bytes());

        let stall = written.stall_cycles
            + read.stall_cycles
            + self.dram.wait(TAG_OUTPUT)?
            + self.dram.wait(TAG_REDUCE)?
            + self.dram.flush()?;
        stats.stall_cycles += div_ceil(stall, ratio);
        Ok(())
    }

    /// Charge one conversion pass per operand that is not contiguous.
    ///
    /// The pass happens once, before the first operator and after the last, so
    /// it is a start-up cost of the layout and not part of the steady state.
    fn account_layout_conversion(&mut self, gemm: Gemm, stats: &mut Stats, widths: OperandWidths) {
        let (m, n, k) = (gemm.m as u64, gemm.n as u64, gemm.k as u64);
        let operand_bytes = [
            widths.act.bytes(m * k),
            widths.weight.bytes(k * n),
            widths.result.bytes(m * n),
        ];
        let moved: u64 = self
            .layouts
            .all()
            .iter()
            .zip(operand_bytes)
            .filter(|(layout, _)| layout.requires_conversion())
            .map(|(_, bytes)| conversion_bytes(bytes))
            .sum();
        if moved == 0 {
            return;
        }
        let bandwidth = {
            let b = self.sram.bandwidth();
            if b > 0 {
                b as f64
            } else {
                self.cfg.memory.bytes_per_cycle.max(1.0)
            }
        };
        stats.layout_conversion_bytes = moved;
        stats.layout_conversion_cycles = (moved as f64 / bandwidth).ceil() as u64;
    }

    /// Account for the DRAM side and fill in the derived metrics.
    ///
    /// The engine's counters keep running across GEMMs, so the report takes the
    /// difference against the snapshot this GEMM started from.
    fn finish(&mut self, mut stats: Stats, snapshot: Snapshot) -> Stats {
        self.dram.finalize();

        stats.dram_read_requests = self.read_buffer.requests;
        stats.dram_read_bytes = self.read_buffer.bytes;
        stats.dram_write_requests = self.write_buffer.requests;
        stats.dram_write_bytes = self.write_buffer.bytes;
        stats.sram_hits = self.sram.hits() - snapshot.hits;
        stats.sram_misses = self.sram.misses() - snapshot.misses;
        stats.sram_conflicted_rows = self.sram.conflicted_rows - snapshot.conflicted_rows;
        stats.sram_peak_bank_load = self.sram.peak_bank_load;
        stats.dram_channels = self.dram.channels();
        stats.dram_interleave_bits = self.dram.interleave_bits();
        stats.dram_bind = self.dram.bind();
        stats.dram_channel_read_bytes = self
            .dram
            .channel_read_bytes()
            .iter()
            .zip(&snapshot.channel_read_bytes)
            .map(|(now, before)| now.saturating_sub(*before))
            .collect();
        stats.dram_channel_write_bytes = self
            .dram
            .channel_write_bytes()
            .iter()
            .zip(&snapshot.channel_write_bytes)
            .map(|(now, before)| now.saturating_sub(*before))
            .collect();

        stats.finalize(
            self.cfg.memory.bytes_per_cycle,
            self.dram.tck_ns(),
            self.cfg.memory.mem_clock_ratio,
        );
        stats
    }

    /// Access one operand element; returns the layout group of its cache line
    /// when that line has to come from DRAM. `width` is the per-element width,
    /// including the block scales an MX format carries (so int4 weights share
    /// lines at 128 elements per 64 B line). `base` is the operand's first
    /// element id: the layout permutes the operand on its own, so only the local
    /// index `id - base` is permuted.
    fn touch(
        &mut self,
        layout: TensorLayout,
        id: i64,
        base: i64,
        shape: (usize, usize),
        width: ElemWidth,
        line_bits: u64,
        tau: usize,
        pinned: bool,
        addrs: &mut Vec<u64>,
    ) -> Option<usize> {
        let (pid, group) = Self::locate(layout, id, base, shape, tau);
        let cached = width.line(pid, line_bits);
        if pinned {
            // The element stays in the array, so its line is fetched only once.
            self.pinned.insert(cached).then_some(group)
        } else {
            // Bank conflicts are scored on the byte address of this access.
            addrs.push(width.addr(pid));
            (!self.sram.access(cached, line_bits / 8)).then_some(group)
        }
    }

    /// Permuted element index and its layout group. The permutation is applied
    /// to the local index and the operand base is added back, so the three
    /// operands keep disjoint address windows under every layout.
    fn locate(
        layout: TensorLayout,
        id: i64,
        base: i64,
        shape: (usize, usize),
        tau: usize,
    ) -> (u64, usize) {
        let local = (id - base) as u64;
        let pid = base as u64 + permuted_id(layout, shape.0, shape.1, local, tau);
        let group = group_of(layout, shape.0, shape.1, local, tau);
        (pid, group)
    }

    /// Cache-line id and byte address of an output element, after the layout
    /// permutation (so writes land in the same channels as reads).
    fn ofmap_line(
        layout: TensorLayout,
        id: i64,
        base: i64,
        shape: (usize, usize),
        width: ElemWidth,
        line_bits: u64,
        tau: usize,
    ) -> (u64, u64) {
        let (pid, _) = Self::locate(layout, id, base, shape, tau);
        (width.line(pid, line_bits), width.addr(pid))
    }

    /// Issue the misses of one array cycle, one stream per layout group, and
    /// return the cycles spent queueing. Under interleaving the group bins are
    /// summed back into the single contiguous span the address bits rotate.
    fn read_groups(&mut self, per_group: &[u64], tag: u64) -> Result<u64, Error> {
        if per_group.iter().all(|&n| n == 0) {
            return Ok(0);
        }
        let line = self.dram.tx_bytes();
        let bytes: Vec<u64> = per_group.iter().map(|&n| n * line).collect();
        let issued = self.dram.issue_grouped(&bytes, false, tag)?;
        self.read_buffer.record(issued.requests, line);
        Ok(issued.stall_cycles)
    }

    /// Write the accumulated output once, at the end of the layer.
    fn write_output(
        &mut self,
        base: i64,
        shape: (usize, usize),
        tau: usize,
        stats: &mut Stats,
    ) -> Result<(), Error> {
        let result = self.cfg.memory.widths().result;
        let groups = group_count(self.layouts.ofmap, shape.0, shape.1, tau);
        // Count the elements per layout group first, then convert the count to
        // bytes: an MX result pays a scale byte per block, so the cost of one
        // element is not a constant.
        let mut counts = vec![0u64; groups];
        for &id in &self.written {
            let g = group_of(
                self.layouts.ofmap,
                shape.0,
                shape.1,
                (id - base) as u64,
                tau,
            );
            counts[g] += 1;
        }
        let per_group: Vec<u64> = counts.iter().map(|&n| result.bytes(n)).collect();
        if per_group.iter().all(|&b| b == 0) {
            return Ok(());
        }
        let issued = self.dram.issue_grouped(&per_group, true, TAG_OUTPUT)?;
        self.write_buffer
            .record(issued.requests, self.dram.tx_bytes());
        let mut stall = issued.stall_cycles + self.dram.wait(TAG_OUTPUT)?;
        stall += self.dram.flush()?;
        stats.stall_cycles += div_ceil(stall, self.cfg.memory.mem_clock_ratio.max(1));
        Ok(())
    }
}
