//! # systolic-scale
//!
//! A SCALE-Sim–style systolic-array accelerator model whose off-chip memory is
//! simulated cycle-accurately by [Ramulator 2.1] through its **interactive**
//! interface: requests are injected one by one, the memory system is ticked a
//! cycle at a time, and completions are drained as they arrive. No memory trace
//! files are involved.
//!
//! The array model is tile-level and analytic (like SCALE-Sim): a GEMM is
//! blocked into `height x width` output tiles, each tile's compute time is
//! `k_len + (m_len-1) + (n_len-1)` cycles, and every operand tile that is not
//! resident in the on-chip buffer is fetched from Ramulator. With
//! `double_buffer` enabled, the next tile's fetch overlaps the current tile's
//! compute; the remaining DRAM latency shows up as stall cycles.
//!
//! Five dataflows are supported: `ws`, `os`, `is`, `ws-os` and **`as-os`**
//! (activations pinned in the array, partial sums accumulated in place), which
//! maps LLM **decode**'s GEMV-like shape well. Architectures are **templates**:
//! see [`PRESETS`] / [`ArchPreset`] for parameterised defaults that can be
//! overridden field by field.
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

/// One-shot entry point: run a single InteractiveMemory-backed simulation and
/// return the performance numbers immediately.
pub fn simulate(cfg: &SimConfig, gemm: Gemm) -> Result<Stats, Error> {
    Simulator::new(cfg.clone(), gemm)?.run()
}

/// Run a GEMM to completion with the given configuration.
pub fn run_gemm(cfg: SimConfig, gemm: Gemm) -> Result<Stats, Error> {
    simulate(&cfg, gemm)
}
