//! Systolic-array family: demand-matrix scheduling, operand residency and the
//! Ramulator-backed DRAM driver.
//!
//! A run folds the GEMM into array-sized tiles, turns each fold into a row of
//! the three demand matrices ([`schedule`]) and walks those rows one array
//! cycle at a time. [`cluster`] holds the split-K / split-N decomposition, and
//! [`operands`] numbers the elements the demand matrices refer to. The compute
//! primitives ([`compute`]) are functional models of the datapath; the cycle
//! model itself is [`engine`].
//!
//! The off-chip side is not systolic-specific and lives one level up in
//! `crate::sim::memory`, shared with the other families.

mod cluster;
mod compute;
mod engine;
mod operands;
mod schedule;

pub use compute::{
    dot, gemm, Arithmetic, Fp16, Fp16xInt4, Fp32, Fp64, Int8xInt4, Mx, MxElem, Pe, F16, I32, I4,
};
pub use engine::Simulator;
