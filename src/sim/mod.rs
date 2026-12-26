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
    dot, gemm, Arithmetic, Fp16, Fp16xInt4, Fp32, Fp64, Int8xInt4, Mx, MxElem, Pe, F16, I32, I4,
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
        crate::config::Implementation::Systolic(_) => Simulator::new(cfg.clone())?.run(gemm),
        crate::config::Implementation::MxCore(mx) => mx::simulate(cfg, mx, gemm),
        crate::config::Implementation::OuterProduct(outer) => outer::simulate(cfg, outer, gemm),
    }
}

/// Run a batched GEMV and return one report per batch.
///
/// The systolic engine builds its hardware once and keeps it alive across the
/// batches, so weights a batch brought on chip (or pinned in the array) are
/// still there for the next one. The MX and outer-product families are analytic
/// tile loops with no cross-batch state, so they run the batches back to back
/// and each one starts cold; that difference is what the reports show.
pub fn run_batch(
    cfg: &crate::config::SimConfig,
    batch: &crate::workload::BatchedGemm,
) -> Result<Vec<crate::stats::Stats>, Error> {
    if batch.batches == 0 {
        return Err(Error::Config("a batch needs at least one GEMM".into()));
    }
    match &cfg.implementation {
        crate::config::Implementation::Systolic(_) => Simulator::new(cfg.clone())?.run_batch(batch),
        crate::config::Implementation::MxCore(mx) => (0..batch.batches)
            .map(|_| mx::simulate(cfg, mx, batch.gemm))
            .collect(),
        crate::config::Implementation::OuterProduct(outer) => (0..batch.batches)
            .map(|_| outer::simulate(cfg, outer, batch.gemm))
            .collect(),
    }
}
