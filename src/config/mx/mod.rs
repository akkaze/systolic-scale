//! Microscaling (MX) tensor-core parameters, shaped after MXCore.
//!
//! MXCore is a HWPE accelerator: software writes a few registers describing the
//! GEMM and the engine streams tiles from the TCDM, computes an
//! outer-product array of `VectorSize × NPE` lanes and accumulates in FP32.
//! Every parameter below is one of those registers, so the model and the RTL
//! share the same vocabulary:
//!
//! * `vector_size` — the dot-product depth, equal to one MX block;
//! * `npe` — the number of parallel dot-product units, equal to the output
//!   tile width;
//! * `reuse` — the A-row reuse factor, equal to the output-buffer depth;
//! * `pipe_regs` — input stages of the elastic pipeline.
//!
//! What it does *not* own is the operand format. An MX element format is a
//! datapath choice ([`crate::config::Datapath`]) and its shared-exponent block
//! size a memory choice ([`crate::config::MemoryConfig::block_size`]), exactly
//! as for any other family: a systolic array or a broadcast outer-product
//! engine can stream the same format. The core only reads the resulting wire
//! width to decide how many elements one transport beat carries.

pub mod presets;

use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::config::{ElemType, ElemWidth, MemoryConfig};

pub use presets::{MxPreset, MX_PRESETS};

/// Source operand format of an MX block.
///
/// The OCP MX specification pairs each element format with a shared `E8M0`
/// scale per 32-element block; only the element format is a knob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MxFormat {
    /// `E5M2`: IEEE-style exponents, two mantissa bits (`FP8`).
    #[default]
    Fp8E5M2,
    /// `E4M3`: one more mantissa bit, no infinity (`FP8ALT`).
    Fp8E4M3,
    /// `E3M2` (`FP6`).
    Fp6E3M2,
    /// `E2M3` (`FP6ALT`).
    Fp6E2M3,
    /// `E2M1` (`FP4`).
    Fp4E2M1,
}

impl MxFormat {
    fn numeric_format(self) -> arpfloat::MxFormat {
        match self {
            Self::Fp8E5M2 => arpfloat::MxFormat::Fp8E5M2,
            Self::Fp8E4M3 => arpfloat::MxFormat::Fp8E4M3,
            Self::Fp6E3M2 => arpfloat::MxFormat::Fp6E3M2,
            Self::Fp6E2M3 => arpfloat::MxFormat::Fp6E2M3,
            Self::Fp4E2M1 => arpfloat::MxFormat::Fp4E2M1,
        }
    }

    /// Element width in bits.
    pub fn bits(&self) -> u32 {
        self.numeric_format().bit_width() as u32
    }

    /// Exponent bits, which set the dynamic range.
    pub fn exponent(&self) -> u32 {
        self.numeric_format().semantics().exponent as u32
    }

    /// Mantissa bits (without the implicit one).
    pub fn mantissa(&self) -> u32 {
        (self.numeric_format().semantics().precision - 1) as u32
    }

    /// Decode one element and apply its block's UE8M0 shared scale.
    ///
    /// The bit-level format rules are provided by the crates.io `mxfloat`
    /// package. A NaN scale makes the decoded block element NaN regardless of
    /// the element bits, as required by the OCP MX specification.
    pub fn decode_value(&self, element_bits: u8, scale_bits: u8) -> f64 {
        let element = self.numeric_format().decode(element_bits).as_f64();
        let scale = arpfloat::MxScale::from_bits(scale_bits).to_float().as_f64();
        element * scale
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Fp8E5M2 => "fp8-e5m2",
            Self::Fp8E4M3 => "fp8-e4m3",
            Self::Fp6E3M2 => "fp6-e3m2",
            Self::Fp6E2M3 => "fp6-e2m3",
            Self::Fp4E2M1 => "fp4-e2m1",
        }
    }

    /// The datapath element type of this format.
    ///
    /// The format is a datapath knob, so a run expresses it as an
    /// [`ElemType`] on the activation and weight operands instead of keeping a
    /// second copy of it inside the MX core.
    pub fn elem_type(&self) -> ElemType {
        match self {
            Self::Fp8E5M2 => ElemType::Fp8E5M2,
            Self::Fp8E4M3 => ElemType::Fp8E4M3,
            Self::Fp6E3M2 => ElemType::Fp6E3M2,
            Self::Fp6E2M3 => ElemType::Fp6E2M3,
            Self::Fp4E2M1 => ElemType::Fp4E2M1,
        }
    }
}

impl std::fmt::Display for MxFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for MxFormat {
    type Err = String;

    /// Accepts the MXCore spellings (`FP8`, `FP8ALT`, `FP6`, `FP6ALT`, `FP4`)
    /// and the explicit ones (`fp8-e5m2`, `fp8-e4m3`, `fp6-e3m2`, `fp6-e2m3`,
    /// `fp4-e2m1`).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase().replace(['_', '.'], "-");
        match s.as_str() {
            "fp8" | "fp8-e5m2" | "e5m2" | "mxfp8" => Ok(Self::Fp8E5M2),
            "fp8alt" | "fp8-e4m3" | "e4m3" | "mxfp8alt" => Ok(Self::Fp8E4M3),
            "fp6" | "fp6-e3m2" | "e3m2" | "mxfp6" => Ok(Self::Fp6E3M2),
            "fp6alt" | "fp6-e2m3" | "e2m3" | "mxfp6alt" => Ok(Self::Fp6E2M3),
            "fp4" | "fp4-e2m1" | "e2m1" | "mxfp4" => Ok(Self::Fp4E2M1),
            other => Err(format!(
                "unknown MX format `{other}` (expected fp8 | fp8alt | fp6 | fp6alt | fp4)"
            )),
        }
    }
}

/// An MX tensor core: `vector_size × npe` MACs per cycle, `reuse` partial-sum
/// slots, MX operands and an FP32 accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MxConfig {
    /// Dot-product depth, one MX block of elements.
    pub vector_size: usize,
    /// Parallel dot-product units; also the output tile width.
    pub npe: usize,
    /// A-row reuse factor; also the output-buffer depth.
    pub reuse: usize,
    /// Input stages of the elastic pipeline.
    pub pipe_regs: usize,
    /// TCDM bus width in bits: the scratchpad's streaming bandwidth.
    pub tcdm_bits: usize,
    /// Datapath lane width in bits. Elements narrower than a lane are packed
    /// (`FP4` puts two per lane) and elements that do not divide it are padded
    /// (`FP6` keeps one per byte); this is what makes an `FP4` run retire two
    /// dot products per transport beat while an `FP6` run retires one.
    pub src_width: usize,
    /// Extra cycles per output tile measured against the RTL, if calibrated.
    pub tile_overhead: usize,
}

impl Default for MxConfig {
    fn default() -> Self {
        Self {
            vector_size: 32,
            npe: 32,
            reuse: 64,
            pipe_regs: 4,
            tcdm_bits: 512,
            src_width: 8,
            tile_overhead: 0,
        }
    }
}

impl MxConfig {
    /// Peak MACs per cycle.
    ///
    /// Each unit retires one `vector_size` dot product per beat, and a packed
    /// format retires `pack` of those per beat, so `FP4` (two elements per
    /// byte lane) reaches twice the element throughput of `FP8` on the same
    /// array. The RTL agrees: it halves `IterCount` for `FP4`, which only adds
    /// up if a beat retires twice the MACs.
    pub fn peak_macs_per_cycle(&self, elem: ElemWidth) -> usize {
        self.vector_size * self.npe * self.pack(elem)
    }

    /// Data-path lanes of the array, independent of how they are packed.
    pub fn lanes(&self) -> usize {
        self.vector_size * self.npe
    }

    /// Dot products one transport beat carries: narrow elements are packed into
    /// a lane, wider-than-lane ones are not.
    pub fn pack(&self, elem: ElemWidth) -> usize {
        let bits = elem.bits as usize;
        if self.src_width > 0 && bits > 0 && self.src_width % bits == 0 {
            (self.src_width / bits).max(1)
        } else {
            1
        }
    }

    /// A-row tiles: how often the M dimension is swept.
    pub fn row_tiles(&self, m: usize) -> usize {
        div_ceil(m, self.reuse)
    }

    /// B-column tiles: how often the N dimension is swept.
    pub fn col_tiles(&self, n: usize) -> usize {
        div_ceil(n, self.npe)
    }

    /// Inner tiles along the reduction axis.
    pub fn inner_tiles(&self, k: usize) -> usize {
        div_ceil(k, self.vector_size)
    }

    /// Iterations one output tile needs, in transport beats.
    ///
    /// This is the RTL's `IterCount`: `K * Reuse / (VectorSize * pack)`. A
    /// packed format (`FP4`, two elements per byte lane) therefore needs half
    /// as many beats as its element count suggests.
    pub fn iterations_per_tile(&self, k: usize, elem: ElemWidth) -> usize {
        div_ceil(k * self.reuse, self.vector_size * self.pack(elem))
    }

    /// Total dot-product iterations of the whole GEMM.
    pub fn iterations(&self, m: usize, n: usize, k: usize, elem: ElemWidth) -> u64 {
        let tiles = self.row_tiles(m) * self.col_tiles(n);
        (tiles * self.iterations_per_tile(k, elem)) as u64
    }

    /// Cycles the array is busy.
    ///
    /// One beat retires one `VectorSize × NPE` outer product, so a full tile
    /// costs `IterCount` beats; each tile additionally pays the elastic
    /// pipeline fill (`pipe_regs`) and whatever per-tile overhead the RTL shows
    /// (`tile_overhead`, measured by `scripts/mxcore_calibrate.sh`). The result
    /// is the 0-based index of the last cycle, like the systolic engine's.
    pub fn compute_cycles(&self, m: usize, n: usize, k: usize, elem: ElemWidth) -> u64 {
        let tiles = (self.row_tiles(m) * self.col_tiles(n)) as u64;
        let per_tile = self.iterations_per_tile(k, elem) as u64
            + self.pipe_regs.max(1) as u64
            + self.tile_overhead as u64;
        (tiles * per_tile).saturating_sub(1)
    }

    /// Bytes one output tile streams in: A rows, B columns and their scales.
    ///
    /// A tile is `reuse × k` elements, B is `k × npe`, and each MX block of
    /// shared-scale elements carries one `E8M0` byte per row and per column
    /// respectively. Elements use their wire width, so `FP6` costs one byte per
    /// element while `FP4` costs half.
    pub fn tile_operand_bytes(&self, k: usize, act: ElemWidth, weight: ElemWidth) -> u64 {
        act.rows_bytes(self.reuse as u64, k as u64) + weight.rows_bytes(self.npe as u64, k as u64)
    }

    /// Bytes one output tile writes: FP32 partials, or the operand format plus
    /// scales when the result is quantized on the way out.
    pub fn tile_result_bytes(&self, result: ElemWidth) -> u64 {
        result.bytes((self.reuse * self.npe) as u64)
    }

    /// Scratchpad cycles to stream one tile in and out at `tcdm_bits`.
    pub fn tile_stream_cycles(
        &self,
        k: usize,
        act: ElemWidth,
        weight: ElemWidth,
        result: ElemWidth,
    ) -> u64 {
        self.stream_cycles(self.tile_operand_bytes(k, act, weight) + self.tile_result_bytes(result))
    }

    /// Scratchpad cycles for `bytes` at the configured bus width.
    pub fn stream_cycles(&self, bytes: u64) -> u64 {
        let per_cycle = (self.tcdm_bits / 8).max(1) as u64;
        div_ceil_u64(bytes, per_cycle)
    }

    /// Bytes per cycle the TCDM can deliver.
    pub fn tcdm_bytes_per_cycle(&self) -> f64 {
        (self.tcdm_bits / 8).max(1) as f64
    }

    /// Relations the RTL requires, checked once instead of assumed later.
    ///
    /// The block size is a memory-side property, so it is read from `mem`
    /// rather than kept here; that is what lets any family use MX formats.
    pub fn validate(&self, mem: &MemoryConfig) -> Result<(), String> {
        if self.vector_size == 0 || self.npe == 0 || self.reuse == 0 {
            return Err("mxcore needs vector-size, npe and reuse >= 1".to_string());
        }
        let block = mem.block_size;
        if block == 0 {
            return Err("mxcore needs a non-zero MX block size".to_string());
        }
        if self.vector_size % block != 0 {
            return Err(format!(
                "vector-size {} must be a multiple of the MX block size {}",
                self.vector_size, block
            ));
        }
        if self.npe % block != 0 && block % self.npe != 0 {
            // The quantizer needs a whole number of blocks per tile row.
            return Err(format!(
                "npe {} and MX block size {} must divide each other",
                self.npe, block
            ));
        }
        if self.tcdm_bits == 0 || self.tcdm_bits % 8 != 0 {
            return Err("tcdm bus width must be a positive multiple of 8 bits".to_string());
        }
        if self.src_width == 0 || self.src_width % 8 != 0 {
            return Err("the source lane width must be a positive multiple of 8 bits".to_string());
        }
        if self.pipe_regs == 0 {
            return Err("mxcore needs at least one pipeline stage".to_string());
        }
        Ok(())
    }

    /// One-line description used by reports and presets.
    pub fn label(&self, mem: &MemoryConfig) -> String {
        format!(
            "vs{}xnpe{} reuse{} {} b{}",
            self.vector_size,
            self.npe,
            self.reuse,
            mem.datapath.act().name(),
            mem.block_size
        )
    }
}

fn div_ceil(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

fn div_ceil_u64(a: u64, b: u64) -> u64 {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp8() -> ElemWidth {
        ElemWidth::of(ElemType::Fp8E5M2, 32)
    }
    fn fp4() -> ElemWidth {
        ElemWidth::of(ElemType::Fp4E2M1, 32)
    }
    fn fp6() -> ElemWidth {
        ElemWidth::of(ElemType::Fp6E3M2, 32)
    }

    #[test]
    fn format_parsing() {
        assert_eq!("FP8".parse::<MxFormat>().unwrap(), MxFormat::Fp8E5M2);
        assert_eq!("fp8alt".parse::<MxFormat>().unwrap(), MxFormat::Fp8E4M3);
        assert_eq!("FP6".parse::<MxFormat>().unwrap(), MxFormat::Fp6E3M2);
        assert_eq!("fp6alt".parse::<MxFormat>().unwrap(), MxFormat::Fp6E2M3);
        assert_eq!("FP4".parse::<MxFormat>().unwrap(), MxFormat::Fp4E2M1);
        assert_eq!("fp4-e2m1".parse::<MxFormat>().unwrap(), MxFormat::Fp4E2M1);
        assert!("fp3".parse::<MxFormat>().is_err());
        // Widths follow the OCP tables: sign + exponent + mantissa.
        assert_eq!(
            MxFormat::Fp8E5M2.exponent() + MxFormat::Fp8E5M2.mantissa() + 1,
            8
        );
        assert_eq!(
            MxFormat::Fp8E4M3.exponent() + MxFormat::Fp8E4M3.mantissa() + 1,
            8
        );
        assert_eq!(
            MxFormat::Fp6E3M2.exponent() + MxFormat::Fp6E3M2.mantissa() + 1,
            6
        );
        assert_eq!(
            MxFormat::Fp6E2M3.exponent() + MxFormat::Fp6E2M3.mantissa() + 1,
            6
        );
        assert_eq!(
            MxFormat::Fp4E2M1.exponent() + MxFormat::Fp4E2M1.mantissa() + 1,
            4
        );
        // The format *is* a datapath element type, so both spellings agree.
        for format in [
            MxFormat::Fp8E5M2,
            MxFormat::Fp8E4M3,
            MxFormat::Fp6E3M2,
            MxFormat::Fp6E2M3,
            MxFormat::Fp4E2M1,
        ] {
            assert_eq!(format.elem_type().name(), format.name());
            assert_eq!(format.elem_type().bits(), format.bits());
        }
    }

    #[test]
    fn tile_loops_match_the_rtl_registers() {
        let mx = MxConfig::default();
        assert_eq!(mx.row_tiles(128), 2); // A_ROW_TILES = M/Reuse
        assert_eq!(mx.col_tiles(128), 4); // B_COL_TILES = N/NPE
        assert_eq!(mx.inner_tiles(128), 4); // INNER_TILES = K/VectorSize
        assert_eq!(mx.iterations_per_tile(128, fp8()), 256); // IterCount
        assert_eq!(mx.iterations(128, 128, 128, fp8()), 2048);
        // Packed FP4 operands put two elements in a lane, so the RTL halves
        // IterCount exactly like the testbench does.
        assert_eq!(mx.pack(fp4()), 2);
        assert_eq!(mx.iterations_per_tile(128, fp4()), 128);
        assert_eq!(mx.iterations(128, 128, 128, fp4()), 1024);
        // FP6 does not divide the lane, so it stays one element per byte.
        assert_eq!(mx.pack(fp6()), 1);
        assert_eq!(fp6().bits, 8);
    }

    #[test]
    fn peak_macs_fill_the_cycles() {
        let mx = MxConfig::default();
        let (m, n, k) = (128usize, 128usize, 128usize);
        let macs = (m * n * k) as u64;
        assert_eq!(
            macs,
            mx.iterations(m, n, k, fp8()) * mx.peak_macs_per_cycle(fp8()) as u64
        );
        let tiles = (mx.row_tiles(m) * mx.col_tiles(n)) as u64;
        assert_eq!(mx.compute_cycles(m, n, k, fp8()), tiles * (256 + 4) - 1);
        // A packed format doubles the MACs per beat, so the same invariant
        // holds one beat count half as large.
        assert_eq!(mx.peak_macs_per_cycle(fp4()), 2048);
        assert_eq!(
            macs,
            mx.iterations(m, n, k, fp4()) * mx.peak_macs_per_cycle(fp4()) as u64
        );
    }

    #[test]
    fn element_values_use_the_shared_mx_scale() {
        // FP4 E2M1 code 0x7 is 6.0; a UE8M0 scale of 0x81 is 2^2.
        assert_eq!(MxFormat::Fp4E2M1.decode_value(0x07, 0x81), 24.0);
        // UE8M0 has no zero: code 0x00 is 2^-127.
        assert_eq!(MxFormat::Fp8E5M2.decode_value(0x3c, 0x00), 2f64.powi(-127));
        // FP6 and FP4 reserve no Infinity encoding, so 0x1f is a finite max.
        assert_eq!(MxFormat::Fp6E3M2.decode_value(0x1f, 0x7f), 28.0);
        assert!(MxFormat::Fp8E5M2.decode_value(0x3c, 0xff).is_nan());
    }

    #[test]
    fn measured_rtl_points_reproduce_the_model() {
        // Two MXCore Verilator runs, both FP4 / VS32 / NPE32 / Reuse64 with a
        // 2 ns clock: 64^3 finished at 495 ns and 128^3 at 2337 ns, and the
        // testbench itself costs ~112 cycles (reset, job acquire, register
        // writes). Subtracting that harness cost leaves the array latency.
        let mx = MxConfig::default();
        let cases = [(64usize, 495.0 / 2.0), (128, 2337.0 / 2.0)];
        for (dim, rtl_cycles) in cases {
            let model = mx.compute_cycles(dim, dim, dim, fp4()) as f64;
            let harness = rtl_cycles - model;
            assert!(
                (111.0..=114.0).contains(&harness),
                "{dim}^3: model {model}, RTL {rtl_cycles}, harness {harness}"
            );
        }
    }

    #[test]
    fn tile_streams_count_scales_per_row() {
        let mx = MxConfig::default();
        // A: 64 x 128 fp8 = 8192 B, B: 128 x 32 = 4096 B, and one scale byte
        // per row per 32-element block: 64 * 4 + 32 * 4 = 384 B.
        assert_eq!(mx.tile_operand_bytes(128, fp8(), fp8()), 8192 + 4096 + 384);
        // FP4 halves the data, FP6 keeps a byte per element.
        assert_eq!(mx.tile_operand_bytes(128, fp4(), fp4()), 4096 + 2048 + 384);
        assert_eq!(mx.tile_operand_bytes(128, fp6(), fp6()), 8192 + 4096 + 384);
        // Quantized results carry one scale per 32 elements; a plain
        // accumulator writes four bytes per element and no scales.
        let elems = (mx.reuse * mx.npe) as u64;
        assert_eq!(mx.tile_result_bytes(fp4()), elems * 4 / 8 + elems / 32);
        assert_eq!(
            mx.tile_result_bytes(ElemWidth::plain(ElemType::Fp32)),
            elems * 4
        );
    }

    #[test]
    fn validation_rejects_impossible_shapes() {
        let mem = MemoryConfig::default();
        let mut mx = MxConfig::default();
        assert!(mx.validate(&mem).is_ok());
        mx.vector_size = 0;
        assert!(mx.validate(&mem).is_err());
        let mut mx = MxConfig::default();
        mx.vector_size = 48; // not a multiple of the 32-element block
        assert!(mx.validate(&mem).is_err());
        let mut mx = MxConfig::default();
        mx.tcdm_bits = 12;
        assert!(mx.validate(&mem).is_err());
        // The block size lives in the memory config, so that is where a zero
        // one is rejected.
        let zero_block = MemoryConfig {
            block_size: 0,
            ..MemoryConfig::default()
        };
        assert!(MxConfig::default().validate(&zero_block).is_err());
    }
}
