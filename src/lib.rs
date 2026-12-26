//! # tensorcore-sim
//!
//! A matrix-multiplication accelerator model whose off-chip memory is simulated
//! cycle-accurately by [Ramulator 2.1].
//!
//! The implementation tree has three families: SCALE-Sim style **systolic
//! arrays**, MXCore-style **microscaling tensor cores**, and **broadcast
//! outer-product arrays**. Systolic operands are folded into array-sized chunks
//! and skewed into demand matrices; the outer-product family instead broadcasts
//! one activation and one weight vector per cycle into output-stationary PEs,
//! with no per-tile wavefront fill or drain. MX cores use their calibrated tile
//! loop and MX operand formats.
//!
//! Seven systolic dataflows are supported: `ws`, `os`, `is`, plus **`as-os`**
//! (activations and partial sums pinned in the array, which maps LLM **decode**
//! well), `ws-os` (pinned weights, batched decode), `rs` (Eyeriss-style row
//! stationary) and `ws-is` (dual stationary reference). Architectures are
//! **templates**: see [`PRESETS`], [`MX_PRESETS`] and [`OUTER_PRESETS`] for
//! parameterised defaults that can be overridden field by field.
//!
//! [Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2
//!
//! ## Example
//!
//! ```no_run
//! use tensorcore_sim::{Gemm, Implementation, SimConfig};
//!
//! let mut cfg = SimConfig::default();
//! if let Implementation::Systolic(array) = &mut cfg.implementation {
//!     array.height = 16;
//!     array.width = 16;
//! }
//! cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
//!
//! let stats = tensorcore_sim::simulate(&cfg, Gemm::new(1024, 1024, 1024))?;
//! println!("{stats}");
//! # Ok::<(), tensorcore_sim::Error>(())
//! ```

pub mod cli;
pub mod config;
pub mod sim;
pub mod stats;
pub mod workload;

pub use config::{
    ArchPreset, ArrayConfig, Dataflow, Datapath, ElemType, ElemWidth, Implementation, MemoryConfig,
    MxConfig, MxFormat, OperandWidths, OuterPreset, OuterProductConfig, ScaleIni, SimConfig,
    SplitAxis, SramConfig, TensorLayout, MX_PRESETS, OUTER_PRESETS, PRESETS,
};
pub use sim::{Error, Simulator};
pub use stats::Stats;
pub use workload::{BatchedGemm, Conv2d, Gemm};

/// One-shot entry point: run a single simulation and
/// return the performance numbers immediately.
pub fn simulate(cfg: &SimConfig, gemm: Gemm) -> Result<Stats, Error> {
    sim::run(cfg, gemm)
}

/// Run a batched GEMV: the same GEMM shape `B` times, either through one shared
/// weight tile (a token batch) or with a weight tile per batch (grouped GEMM).
/// One report comes back per batch, in order.
pub fn simulate_batch(cfg: &SimConfig, batch: &BatchedGemm) -> Result<Vec<Stats>, Error> {
    sim::run_batch(cfg, batch)
}

/// Run a GEMM to completion with the given configuration.
pub fn run_gemm(cfg: SimConfig, gemm: Gemm) -> Result<Stats, Error> {
    simulate(&cfg, gemm)
}
