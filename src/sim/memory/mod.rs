//! Memory subsystem: scratchpad, request buffers and the DRAM driver.
//!
//! The on-chip scratchpad and the read/write request paths are separate
//! modules; off-chip timing comes from a cycle-accurate DRAM model rather than
//! an estimated bandwidth.

mod dram;
mod read_buffer;
mod scratchpad;
mod write_buffer;

pub(crate) use dram::Dram;
pub(crate) use read_buffer::ReadBuffer;
pub(crate) use scratchpad::Scratchpad;
pub(crate) use write_buffer::WriteBuffer;
