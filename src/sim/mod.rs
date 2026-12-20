//! Simulation engine: demand scheduling, operand residency and DRAM driving.

mod compute;
mod engine;
mod memory;
mod operands;
mod schedule;

pub use engine::{Error, Simulator};
