//! Configuration types: implementation tree, memory hierarchy and the full
//! simulator configuration.
//!
//! The three implementation families each own a subdirectory — [`systolic`]
//! (array geometry, dataflows, SCALE-Sim templates and `.cfg` reading),
//! [`mx`] (microscaling tensor cores) and [`outer`] (broadcast outer-product
//! engines) — and export their parameters and presets from there. What is
//! genuinely shared stays here: the datapath ([`datapath`]), the memory
//! hierarchy ([`memory`]), the [`Implementation`] tree and [`SimConfig`].

pub mod datapath;
pub mod memory;
pub mod mx;
pub mod outer;
pub mod systolic;

use std::path::PathBuf;

pub use datapath::{Datapath, ElemType, ElemWidth, OperandWidths};
pub use memory::{
    DramBind, GroupBalance, Lanes, Layouts, Reduction, SplitAxis, SramConfig, TensorLayout,
};
pub use mx::{MxConfig, MxFormat, MxPreset, MX_PRESETS};
pub use outer::{OuterPreset, OuterProductConfig, OUTER_PRESETS};
pub use systolic::{ArchPreset, ArrayConfig, Dataflow, Resident, ScaleIni, Skeleton, PRESETS};

/// The implementation a run describes.
///
/// The model is a tree, not a flat list of names: the outer level is the
/// **family** and the inner level is that family's own variant. A systolic
/// array is parameterised by its geometry and dataflow (`ws`, `os`, `is`,
/// `as`, …); an MX core by its dot-product depth, unit count, reuse depth and
/// MX format; a broadcast outer-product engine by its output-tile geometry and
/// fixed MAC latency. Keeping these levels apart is what lets `as`/`ws`/`os`
/// stay sub-variants of *one* family instead of becoming siblings of an
/// unrelated engine.
#[derive(Debug, Clone)]
pub enum Implementation {
    /// A SCALE-Sim style systolic array driven by demand matrices.
    Systolic(ArrayConfig),
    /// An MXCore style microscaling tensor core.
    MxCore(MxConfig),
    /// A broadcast outer-product array with output-stationary accumulators.
    OuterProduct(OuterProductConfig),
}

impl Default for Implementation {
    fn default() -> Self {
        Self::Systolic(ArrayConfig::default())
    }
}

impl Implementation {
    /// Stable family name used by reports and the CLI.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Systolic(_) => "systolic",
            Self::MxCore(_) => "mxcore",
            Self::OuterProduct(_) => "outer",
        }
    }

    /// Family plus variant, e.g. `systolic ws` or `mxcore vs32xnpe32 …`.
    ///
    /// The element format is part of the label only where it belongs to the
    /// variant (an MX core's operand format); for the other families it is a
    /// datapath setting reported separately.
    pub fn label(&self, mem: &MemoryConfig) -> String {
        match self {
            Self::Systolic(a) => format!("systolic {}", a.dataflow),
            Self::MxCore(m) => format!("mxcore {}", m.label(mem)),
            Self::OuterProduct(o) => format!("outer {}", o.label()),
        }
    }

    /// MAC slots available per cycle, summed over clusters where relevant.
    ///
    /// The width comes from the memory configuration: a packed format makes an
    /// MX core retire more dot products per beat, and the systolic/outer
    /// families do not care how wide the elements are.
    pub fn peak_macs_per_cycle(&self, mem: &MemoryConfig) -> usize {
        match self {
            Self::Systolic(a) => a.peak_macs_per_cycle(),
            Self::MxCore(m) => m.peak_macs_per_cycle(mem.widths().act),
            Self::OuterProduct(o) => o.peak_macs_per_cycle(),
        }
    }

    /// `Tin` / `Tout` of the datapath: inputs entering and results leaving per
    /// cycle. A systolic or outer-product array reports its height / width; an
    /// MX core its dot-product depth / unit count.
    pub fn tin(&self) -> usize {
        match self {
            Self::Systolic(a) => a.tin(),
            Self::MxCore(m) => m.vector_size,
            Self::OuterProduct(o) => o.rows,
        }
    }

    pub fn tout(&self) -> usize {
        match self {
            Self::Systolic(a) => a.tout(),
            Self::MxCore(m) => m.npe,
            Self::OuterProduct(o) => o.cols,
        }
    }

    pub fn systolic(&self) -> Option<&ArrayConfig> {
        match self {
            Self::Systolic(a) => Some(a),
            _ => None,
        }
    }

    pub fn mxcore(&self) -> Option<&MxConfig> {
        match self {
            Self::MxCore(m) => Some(m),
            _ => None,
        }
    }

    pub fn outer_product(&self) -> Option<&OuterProductConfig> {
        match self {
            Self::OuterProduct(o) => Some(o),
            _ => None,
        }
    }
}

/// Memory hierarchy configuration.
#[derive(Debug, Clone)]
pub struct MemoryConfig {
    /// Path to a Ramulator 2.1 YAML config (External frontend).
    pub dram_config: PathBuf,
    /// Override the DRAM channel count by replicating the controller list;
    /// 0 keeps whatever the YAML declares.
    pub dram_channels: usize,
    /// Override `channel_mapper.interleave_bits`; `None` keeps the YAML value.
    pub dram_interleave_bits: Option<usize>,
    /// On-chip buffer capacity in KiB.
    pub sram_kb: usize,
    /// Logical channels (banks) of that buffer.
    pub sram: SramConfig,
    /// Address generator of the three operands. One layout per operand: the
    /// reduction axis stays contiguous inside a port band, which the operands
    /// reach on different dimensions.
    pub layout: Layouts,
    /// Whether the channels are picked by the address bits of one contiguous
    /// span or by the layout group of every slice.
    pub dram_bind: DramBind,
    /// Static slices per operand; zero derives the slice width.
    pub lanes: Lanes,
    /// How a split-K run combines the per-cluster partial sums.
    pub reduction: Reduction,
    /// PE datapath: activation / weight / accumulator element types. Drives
    /// per-operand element widths for cache-line occupancy and DRAM traffic.
    pub datapath: Datapath,
    /// Elements sharing one `E8M0` scale when the datapath uses a microscaling
    /// format. Formats without a shared scale ignore it.
    pub block_size: usize,
    /// Write `C` back in the operand's element format instead of the
    /// accumulator's. Only a microscaling operand format makes a difference.
    pub quantize_result: bool,
    /// Sustained bus bandwidth in bytes per DRAM cycle.
    pub bytes_per_cycle: f64,
    /// DRAM cycles per array cycle (1 = same clock).
    pub mem_clock_ratio: u64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            dram_config: PathBuf::from("configs/ddr4_2400.yaml"),
            dram_channels: 0,
            dram_interleave_bits: None,
            sram_kb: 256,
            sram: SramConfig::default(),
            layout: Layouts::default(),
            dram_bind: DramBind::Interleave,
            lanes: Lanes::default(),
            reduction: Reduction::default(),
            datapath: Datapath::Fp32,
            block_size: 32,
            quantize_result: true,
            bytes_per_cycle: 64.0,
            mem_clock_ratio: 1,
        }
    }
}

impl MemoryConfig {
    /// Activation element width in bits.
    pub fn act_bits(&self) -> u32 {
        self.datapath.act().bits()
    }
    /// Weight element width in bits.
    pub fn weight_bits(&self) -> u32 {
        self.datapath.weight().bits()
    }
    /// Accumulator / output element width in bits.
    pub fn acc_bits(&self) -> u32 {
        self.datapath.acc().bits()
    }
    /// Legacy accessor: activation element width in bytes.
    pub fn elem_bytes(&self) -> usize {
        (self.act_bits() as usize + 7) / 8
    }

    /// Wire widths of the three operands and of the accumulator.
    ///
    /// This is what the timing model reads: a plain format yields its own bit
    /// width with no scales, an MX format adds one `E8M0` byte per block, and a
    /// quantising result is written in the operand format rather than the
    /// accumulator's.
    pub fn widths(&self) -> OperandWidths {
        let act = ElemWidth::of(self.datapath.act(), self.block_size);
        let weight = ElemWidth::of(self.datapath.weight(), self.block_size);
        let acc = ElemWidth::of(self.datapath.acc(), self.block_size);
        let result = if self.datapath.act().is_mx() && self.quantize_result {
            act
        } else {
            acc
        };
        OperandWidths {
            act,
            weight,
            result,
            acc,
        }
    }

    /// Scale bytes the three tensors carry, in `A`, `B`, `C` order.
    ///
    /// Zero unless the corresponding operand uses a microscaling format; the
    /// per-run reports use it to show how much of the traffic is scales.
    pub fn scale_bytes(&self, m: usize, n: usize, k: usize) -> u64 {
        let w = self.widths();
        let tensors = [
            (w.act, m as u64 * k as u64),
            (w.weight, k as u64 * n as u64),
            (w.result, m as u64 * n as u64),
        ];
        tensors
            .iter()
            .filter(|(width, _)| width.scaled())
            .map(|(width, elems)| elems.div_ceil(width.block as u64))
            .sum()
    }

    /// Independent transfer streams the memory side can serve in one cycle.
    ///
    /// These are *equivalent* ports, not physical pins of one structure. A DRAM
    /// channel, an SRAM bank and one port of a bank all describe the same thing
    /// to this model: a stream that moves one slice per cycle on its own. A
    /// datapath that calls its width "16 ports" can therefore be expressed
    /// either as 16 DRAM channels or as, say, 8 banks × 2 ports; whichever knob
    /// is enabled wider decides how many slices one cycle can actually spread
    /// over.
    ///
    /// Every parallelism check is made against this count and never against the
    /// array geometry: [`GroupBalance`] compares the per-cycle slice count with
    /// it, and the report warns when fewer slices than ports are in flight. The
    /// array's `width` only sets how much an operand *demands* per cycle, which
    /// is what the slice width is derived from.
    ///
    /// [`GroupBalance`]: crate::config::GroupBalance
    pub fn ports(&self) -> usize {
        let sram = self.sram.banks * self.sram.ports.max(1);
        self.dram_channels.max(sram)
    }
}

/// Full simulator configuration.
#[derive(Debug, Clone, Default)]
pub struct SimConfig {
    /// Which implementation family and variant this run describes.
    pub implementation: Implementation,
    pub memory: MemoryConfig,
    /// Overlap the next tile's DRAM fetch with the current tile's compute.
    pub double_buffer: bool,
    /// Write each output cache line back as soon as its last update has been
    /// computed, instead of one bulk write-back at the end of the layer.
    pub stream_writeback: bool,
}

impl SimConfig {
    pub fn new(implementation: Implementation, memory: MemoryConfig) -> Self {
        Self {
            implementation,
            memory,
            double_buffer: true,
            stream_writeback: false,
        }
    }

    /// The systolic sub-configuration, if this run is a systolic array.
    pub fn systolic(&self) -> Result<&ArrayConfig, String> {
        self.implementation
            .systolic()
            .ok_or_else(|| "this configuration is not a systolic array".to_string())
    }

    /// The MX core sub-configuration, if this run is an MX tensor core.
    pub fn mxcore(&self) -> Result<&MxConfig, String> {
        self.implementation
            .mxcore()
            .ok_or_else(|| "this configuration is not an MX core".to_string())
    }

    /// The outer-product sub-configuration, if selected.
    pub fn outer_product(&self) -> Result<&OuterProductConfig, String> {
        self.implementation
            .outer_product()
            .ok_or_else(|| "this configuration is not an outer-product engine".to_string())
    }

    /// Relations between the parallelism counts this model exposes. Every count
    /// is a plain parameter; only the relations below are fixed, and they live
    /// here rather than being assumed somewhere in the simulator.
    ///
    /// | count | constraint |
    /// |-------|-----------|
    /// | `dram_channels` | 1 or a power of two: `CacheLineInterleave` reads the channel out of the address bits |
    /// | `sram.banks` | 0 (model off) or ≥ 1 together with a non-empty bank word |
    /// | `array.clusters` | ≥ 1 |
    /// | `memory.lanes` | 0 (derive the slice) or ≥ 1, only with a blocked layout |
    /// | `memory.layout` | per operand; a layout binding needs a blocked operand and ≥ 2 channels |
    ///
    /// `dram_channels` and `sram.banks × sram.ports` are interchangeable: both
    /// count the streams that move one slice per cycle (see
    /// [`MemoryConfig::ports`]). Their sum is therefore not constrained, only
    /// compared — the narrower side throttles, which the run reports through
    /// [`GroupBalance`] instead of being rejected here, exactly like the slice
    /// count that does not divide the channel count.
    pub fn validate(&self) -> Result<(), String> {
        let mem = &self.memory;
        if mem.dram_channels > 1 && !mem.dram_channels.is_power_of_two() {
            return Err(format!(
                "dram channels must be a power of two (CacheLineInterleave), got {}",
                mem.dram_channels
            ));
        }
        if mem.sram.banks > 0 && mem.sram.bank_width_b == 0 {
            return Err("sram banks need a non-empty bank word".to_string());
        }
        // The shared scale every MX format carries is a memory-side property:
        // it applies to whichever family streams those elements.
        if mem.block_size == 0 {
            return Err("the MX block size must be at least 1".to_string());
        }
        // Family-specific relations live with that family, so the top level only
        // dispatches: a systolic array checks its cluster count, an MX core its
        // dot-product and block geometry, an outer product its tile shape.
        match &self.implementation {
            Implementation::Systolic(array) => {
                if array.clusters == 0 {
                    return Err("clusters must be at least 1".to_string());
                }
            }
            Implementation::MxCore(mx) => mx.validate(mem)?,
            Implementation::OuterProduct(outer) => outer.validate()?,
        }
        let sliced = mem.lanes.act.max(mem.lanes.weight).max(mem.lanes.acc) > 1;
        if sliced && !mem.layout.any_blocked() {
            return Err("lanes slice a blocked tensor: add a blocked layout".to_string());
        }
        if matches!(mem.dram_bind, DramBind::Layout) {
            if !mem.layout.any_blocked() {
                return Err(
                    "layout binding needs a blocked layout (channel | token | skewed)".to_string(),
                );
            }
            if mem.dram_interleave_bits.is_some() {
                return Err(
                    "layout binding derives the slab width; drop the interleave-bits override"
                        .to_string(),
                );
            }
            if mem.dram_channels == 1 {
                return Err(
                    "layout binding needs two or more channels: every slice would share one"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout_bound() -> SimConfig {
        let mut cfg = SimConfig::default();
        cfg.memory.dram_channels = 16;
        cfg.memory.layout = Layouts::reduce_contiguous(0);
        cfg.memory.dram_bind = DramBind::Layout;
        cfg
    }

    #[test]
    fn valid_counts_pass() {
        // Any lane / channel / bank / cluster count is a parameter; only the
        // relations in `validate` are fixed.
        for (channels, banks, clusters, lanes) in [
            (1usize, 0usize, 1usize, 16usize),
            (4, 8, 2, 4),
            (16, 32, 4, 16),
            (64, 0, 8, 64),
        ] {
            let mut cfg = layout_bound();
            cfg.memory.dram_channels = channels;
            // A layout binding needs two or more streams to bind to.
            cfg.memory.dram_bind = if channels < 2 {
                DramBind::Interleave
            } else {
                DramBind::Layout
            };
            cfg.memory.sram.banks = banks;
            if let Implementation::Systolic(a) = &mut cfg.implementation {
                a.clusters = clusters;
            }
            cfg.memory.lanes = Lanes::uniform(lanes);
            assert!(
                cfg.validate().is_ok(),
                "{channels}/{banks}/{clusters}/{lanes}"
            );
        }
    }

    #[test]
    fn non_power_of_two_channels_are_rejected() {
        let mut cfg = layout_bound();
        cfg.memory.dram_channels = 6;
        assert!(cfg.validate().is_err());
        cfg.memory.dram_channels = 0;
        assert!(cfg.validate().is_ok(), "0 keeps the config's own count");
    }

    #[test]
    fn binding_needs_compatible_knobs() {
        // Layout binding on a contiguous layout has no groups to bind.
        let mut cfg = layout_bound();
        cfg.memory.layout = Layouts::default();
        assert!(cfg.validate().is_err());
        // Lanes need a blocked layout too.
        let mut cfg = layout_bound();
        cfg.memory.dram_bind = DramBind::Interleave;
        cfg.memory.layout = Layouts::default();
        cfg.memory.lanes = Lanes::uniform(4);
        assert!(cfg.validate().is_err());
        // A single channel cannot carry a layout binding.
        let mut cfg = layout_bound();
        cfg.memory.dram_channels = 1;
        assert!(cfg.validate().is_err());
        // The slab width is derived, not configured.
        let mut cfg = layout_bound();
        cfg.memory.dram_interleave_bits = Some(3);
        assert!(cfg.validate().is_err());
        // A bank model needs a bank word.
        let mut cfg = layout_bound();
        cfg.memory.sram.banks = 8;
        cfg.memory.sram.bank_width_b = 0;
        assert!(cfg.validate().is_err());
        // Zero clusters is not a configuration.
        let mut cfg = layout_bound();
        if let Implementation::Systolic(a) = &mut cfg.implementation {
            a.clusters = 0;
        }
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn channels_and_banks_count_the_same_thing() {
        // Either knob can express the port count; the wider one decides.
        let mut cfg = SimConfig::default();
        cfg.memory.dram_channels = 16;
        assert_eq!(cfg.memory.ports(), 16);
        cfg.memory.dram_channels = 0;
        cfg.memory.sram = SramConfig {
            banks: 8,
            bank_width_b: 16,
            ports: 2,
        };
        assert_eq!(cfg.memory.ports(), 16, "8 banks x 2 ports");
        cfg.memory.dram_channels = 32;
        assert_eq!(cfg.memory.ports(), 32);
    }
}
