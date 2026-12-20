//! Simulation engine: tile scheduling, residency and DRAM driving.

mod compute;
mod engine;
mod memory;
mod tile;

pub use engine::{Error, Simulator};
