//! Memory subsystem: scratchpad, request buffers and the DRAM driver.
//!
//! Modelled after SCALE-Sim's `memory/` package — the on-chip scratchpad and
//! the read/write request paths are separate modules — but the off-chip timing
//! comes from Ramulator's interactive interface rather than estimated
//! bandwidth.

mod dram;
mod read_buffer;
mod scratchpad;
mod write_buffer;

pub(crate) use dram::Dram;
pub(crate) use read_buffer::ReadBuffer;
pub(crate) use scratchpad::Scratchpad;
pub(crate) use write_buffer::WriteBuffer;
