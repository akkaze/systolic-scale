//! # systolic-scale
//!
//! A systolic-array accelerator model whose off-chip memory is simulated
//! cycle-accurately by [Ramulator 2.1].
//!
//! The array is driven by SCALE-Sim style **demand matrices**: the operands of
//! a GEMM are folded into array-sized chunks, skewed to match the systolic
//! pipeline, and each demand row costs exactly one cycle. For the `ws`, `os`
//! and `is` dataflows the cycle counts, SRAM access counts, mapping efficiency
//! and compute utilization match SCALE-Sim's reports. Every element that is not
//! already in the on-chip buffer becomes a DRAM request, and the DRAM latency
//! that cannot be hidden shows up as stall cycles.
//!
//! Seven dataflows are supported: `ws`, `os`, `is`, plus **`as-os`**
//! (activations and partial sums pinned in the array, which maps LLM **decode**
//! well), `ws-os` (pinned weights, batched decode), `rs` (Eyeriss-style row
//! stationary) and `ws-is` (dual stationary reference). Architectures are
//! **templates**: see [`PRESETS`] / [`ArchPreset`] for parameterised defaults
//! that can be overridden field by field.
//!
//! [Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2
//!
//! ## Example
//!
//! ```no_run
//! use systolic_scale::{Gemm, SimConfig, Simulator};
//!
//! let mut cfg = SimConfig::default();
//! cfg.array.height = 16;
//! cfg.array.width = 16;
//! cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
//!
//! let stats = Simulator::new(cfg, Gemm::new(1024, 1024, 1024))?.run()?;
//! println!("{stats}");
//! # Ok::<(), systolic_scale::Error>(())
//! ```

pub mod cli;
pub mod config;
pub mod sim;
pub mod stats;
pub mod workload;

pub use config::{ArchPreset, ArrayConfig, Dataflow, MemoryConfig, ScaleIni, SimConfig, PRESETS};
pub use sim::{Error, Simulator};
pub use stats::Stats;
pub use workload::{Conv2d, Gemm};

/// One-shot entry point: run a single simulation and
/// return the performance numbers immediately.
pub fn simulate(cfg: &SimConfig, gemm: Gemm) -> Result<Stats, Error> {
    Simulator::new(cfg.clone(), gemm)?.run()
}

/// Run a GEMM to completion with the given configuration.
pub fn run_gemm(cfg: SimConfig, gemm: Gemm) -> Result<Stats, Error> {
    simulate(&cfg, gemm)
}
