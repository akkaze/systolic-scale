//! Simulation engine: one shared Ramulator-backed memory backend and one
//! subdirectory per implementation family.
//!
//! The families are kept apart on purpose. `systolic` walks SCALE-Sim style
//! demand matrices cycle by cycle, `mx` runs the MXCore tile loop and `outer`
//! issues one broadcast outer product per cycle; each owns its own timing
//! model and statistics detail. What they share is below them: the DRAM and
//! scratchpad backend in `memory`, the [`Error`] type, and the dispatch in
//! [`run`].

mod memory;
mod mx;
mod outer;
mod systolic;

pub use systolic::Simulator;
pub use systolic::{
    dot, gemm, Arithmetic, Fp16, Fp16xInt4, Fp32, Fp64, Int8xInt4, Pe, F16, I32, I4,
};

/// Errors raised while running a simulation.
#[derive(Debug)]
pub enum Error {
    /// The Ramulator config could not be loaded or a request was rejected
    /// indefinitely.
    Dram(String),
    /// The requested combination of knobs cannot be simulated.
    Config(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Dram(m) => write!(f, "DRAM error: {m}"),
            Error::Config(m) => write!(f, "config error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Run one simulation with whichever implementation family the config selects.
pub fn run(
    cfg: &crate::config::SimConfig,
    gemm: crate::workload::Gemm,
) -> Result<crate::stats::Stats, Error> {
    match &cfg.implementation {
        crate::config::Implementation::Systolic(_) => Simulator::new(cfg.clone(), gemm)?.run(),
        crate::config::Implementation::MxCore(mx) => mx::simulate(cfg, mx, gemm),
        crate::config::Implementation::OuterProduct(outer) => outer::simulate(cfg, outer, gemm),
    }
}
