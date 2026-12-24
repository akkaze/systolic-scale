//! Parameterised MX tensor-core templates (MXCore).

use std::path::PathBuf;

use crate::config::{Implementation, MemoryConfig, SimConfig};

use super::{MxConfig, MxFormat};

/// A parameterised MX tensor-core template (MXCore).
///
/// Mirrors the systolic [`ArchPreset`] for the microscaling family: the shape
/// of the array is `vector_size × npe`, the output buffer holds `reuse` partial
/// sums, and the operand format decides the streaming width.
///
/// [`ArchPreset`]: crate::config::ArchPreset
#[derive(Debug, Clone, Copy)]
pub struct MxPreset {
    pub name: &'static str,
    pub description: &'static str,
    pub mx: MxConfig,
    pub sram_kb: usize,
    pub bytes_per_cycle: f64,
}

impl MxPreset {
    pub fn to_config(&self, dram_config: impl Into<PathBuf>) -> SimConfig {
        SimConfig {
            implementation: Implementation::MxCore(self.mx),
            memory: MemoryConfig {
                dram_config: dram_config.into(),
                sram_kb: self.sram_kb,
                bytes_per_cycle: self.bytes_per_cycle,
                ..MemoryConfig::default()
            },
            double_buffer: true,
            stream_writeback: false,
        }
    }
}

/// Built-in MX tensor-core templates.
///
/// The three shapes are the 1K-MAC configurations the MXCore repository lists
/// as tested, so a template is directly comparable with an RTL run.
pub const MX_PRESETS: &[MxPreset] = &[
    MxPreset {
        name: "mxcore-32x32",
        description: "MXCore, 32 dot-product lanes x 32 units, FP8 operands, reuse 64",
        mx: MxConfig {
            vector_size: 32,
            npe: 32,
            reuse: 64,
            pipe_regs: 4,
            src: MxFormat::Fp8E5M2,
            block_size: 32,
            quantize: true,
            tcdm_bits: 512,
            src_width: 8,
            tile_overhead: 0,
        },
        sram_kb: 256,
        bytes_per_cycle: 64.0,
    },
    MxPreset {
        name: "mxcore-16x64",
        description: "MXCore, 16 dot-product lanes x 64 units, FP4 operands, reuse 64",
        mx: MxConfig {
            vector_size: 16,
            npe: 64,
            reuse: 64,
            pipe_regs: 4,
            src: MxFormat::Fp4E2M1,
            block_size: 32,
            quantize: true,
            tcdm_bits: 512,
            src_width: 8,
            tile_overhead: 0,
        },
        sram_kb: 256,
        bytes_per_cycle: 64.0,
    },
    MxPreset {
        name: "mxcore-8x128",
        description: "MXCore, 8 dot-product lanes x 128 units, FP4 operands, reuse 128",
        mx: MxConfig {
            vector_size: 8,
            npe: 128,
            reuse: 128,
            pipe_regs: 4,
            src: MxFormat::Fp4E2M1,
            block_size: 32,
            quantize: true,
            tcdm_bits: 512,
            src_width: 8,
            tile_overhead: 0,
        },
        sram_kb: 256,
        bytes_per_cycle: 64.0,
    },
];
