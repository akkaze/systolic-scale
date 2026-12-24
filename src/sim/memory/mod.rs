//! Memory subsystem: layout, on-chip SRAM (banks + residency), request buffers
//! and the DRAM driver.

mod dram;
mod dram_config;
mod layout;
mod read_buffer;
mod sram;
mod write_buffer;

pub(crate) use dram::Dram;
pub(crate) use layout::{conversion_bytes, group_count, group_of, permuted_id};
pub(crate) use read_buffer::ReadBuffer;
pub(crate) use sram::Sram;
pub(crate) use write_buffer::WriteBuffer;
