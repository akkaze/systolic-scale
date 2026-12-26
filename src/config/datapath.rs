//! PE datapath / precision configuration.
//!
//! The three operand types — **activation**, **weight** and **accumulator** —
//! are independent, so mixed-precision datapaths such as **fp16 × int4 → f32**
//! (the common quantised-LLM decode path) are expressible. The datapath is the
//! single source of truth for element widths; the timing model derives cache
//! line occupancy and DRAM traffic from it.
//!
//! Element formats are a dimension of their own, not a property of an
//! implementation family: the microscopic (MX) formats below carry a shared
//! `E8M0` exponent per block of elements, and [`ElemWidth`] turns such a format
//! into the bits an element really occupies on the wire. A systolic array, a
//! broadcast outer-product engine and a microscaling core all read their widths
//! from here, so none of them is limited to the formats another family happens
//! to support.

use std::str::FromStr;

/// Width of one operand element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElemType {
    Fp32,
    Fp16,
    /// Brain float 16 (same width as f16, different exponent/mantissa split).
    Bf16,
    Int32,
    Int8,
    /// Signed 4-bit integer (two per byte).
    Int4,
    /// Microscaling `E5M2` (OCP `FP8`).
    Fp8E5M2,
    /// Microscaling `E4M3` (OCP `FP8ALT`).
    Fp8E4M3,
    /// Microscaling `E3M2` (OCP `FP6`).
    Fp6E3M2,
    /// Microscaling `E2M3` (OCP `FP6ALT`).
    Fp6E2M3,
    /// Microscaling `E2M1` (OCP `FP4`).
    Fp4E2M1,
}

impl ElemType {
    /// Width in bits of the element itself.
    pub fn bits(self) -> u32 {
        match self {
            ElemType::Fp32 | ElemType::Int32 => 32,
            ElemType::Fp16 | ElemType::Bf16 => 16,
            ElemType::Fp8E5M2 | ElemType::Fp8E4M3 | ElemType::Int8 => 8,
            ElemType::Fp6E3M2 | ElemType::Fp6E2M3 => 6,
            ElemType::Fp4E2M1 | ElemType::Int4 => 4,
        }
    }

    /// Bits one element occupies on the wire.
    ///
    /// Elements that divide a byte lane are packed (`FP4` and `int4` put two per
    /// byte); `FP6` does not divide it, so it keeps one element per byte instead
    /// of being bit-packed. This is the width the address and traffic model use.
    pub fn wire_bits(self) -> u32 {
        match self {
            ElemType::Fp6E3M2 | ElemType::Fp6E2M3 => 8,
            other => other.bits(),
        }
    }

    /// Whether the format is a microscaling one, i.e. carries a shared `E8M0`
    /// scale per block.
    pub fn is_mx(self) -> bool {
        matches!(
            self,
            ElemType::Fp8E5M2
                | ElemType::Fp8E4M3
                | ElemType::Fp6E3M2
                | ElemType::Fp6E2M3
                | ElemType::Fp4E2M1
        )
    }

    /// Short human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            ElemType::Fp32 => "fp32",
            ElemType::Fp16 => "fp16",
            ElemType::Bf16 => "bf16",
            ElemType::Int32 => "int32",
            ElemType::Int8 => "int8",
            ElemType::Int4 => "int4",
            ElemType::Fp8E5M2 => "fp8-e5m2",
            ElemType::Fp8E4M3 => "fp8-e4m3",
            ElemType::Fp6E3M2 => "fp6-e3m2",
            ElemType::Fp6E2M3 => "fp6-e2m3",
            ElemType::Fp4E2M1 => "fp4-e2m1",
        }
    }
}

impl FromStr for ElemType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase().replace(['_', '.'], "-");
        Ok(match s.as_str() {
            "fp32" | "f32" => ElemType::Fp32,
            "fp16" | "f16" => ElemType::Fp16,
            "bf16" => ElemType::Bf16,
            "int32" | "i32" => ElemType::Int32,
            "int8" | "i8" => ElemType::Int8,
            "int4" | "i4" => ElemType::Int4,
            // The OCP spellings and the explicit exponent/mantissa ones are the
            // same formats; MXCore's FP8ALT/FP6ALT are the extra-mantissa ones.
            "fp8" | "fp8-e5m2" | "e5m2" | "mxfp8" => ElemType::Fp8E5M2,
            "fp8alt" | "fp8-e4m3" | "e4m3" | "mxfp8alt" => ElemType::Fp8E4M3,
            "fp6" | "fp6-e3m2" | "e3m2" | "mxfp6" => ElemType::Fp6E3M2,
            "fp6alt" | "fp6-e2m3" | "e2m3" | "mxfp6alt" => ElemType::Fp6E2M3,
            "fp4" | "fp4-e2m1" | "e2m1" | "mxfp4" => ElemType::Fp4E2M1,
            other => return Err(format!("unknown element type: {other}")),
        })
    }
}

/// One operand element as it is laid out in memory: its wire width plus the
/// block of elements that share one `E8M0` scale byte.
///
/// `block == 0` means "no shared scale", which is what every plain format
/// reduces to; the accessors then degenerate to the plain bit arithmetic, so a
/// non-MX run keeps exactly the numbers it had before MX existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElemWidth {
    /// Bits one element occupies on the wire (packed for sub-byte formats,
    /// padded to a byte for `FP6`).
    pub bits: u32,
    /// Elements sharing one scale byte; zero when the format has none.
    pub block: usize,
}

impl ElemWidth {
    /// Width of `elem`, with scales only when the format is a microscaling one.
    pub fn of(elem: ElemType, block: usize) -> Self {
        Self {
            bits: elem.wire_bits(),
            block: if elem.is_mx() { block } else { 0 },
        }
    }

    /// Width of a plain (non-microscaling) operand.
    pub fn plain(elem: ElemType) -> Self {
        Self::of(elem, 0)
    }

    /// Whether elements carry a shared scale.
    pub fn scaled(&self) -> bool {
        self.block > 0
    }

    /// Bit offset of element `pid` in a semantically linear operand laid out as
    /// consecutive blocks, each followed by its scale byte.
    pub fn bit_offset(&self, pid: u64) -> u64 {
        let bits = self.bits as u64;
        if self.block == 0 {
            pid * bits
        } else {
            let block = self.block as u64;
            (pid / block) * (block * bits + 8) + (pid % block) * bits
        }
    }

    /// Cache-line id holding element `pid`.
    pub fn line(&self, pid: u64, line_bits: u64) -> u64 {
        self.bit_offset(pid) / line_bits.max(1)
    }

    /// Byte address of element `pid` (used to score bank conflicts).
    pub fn addr(&self, pid: u64) -> u64 {
        self.bit_offset(pid) / 8
    }

    /// Bytes `elems` elements occupy: packed data, the byte its last element
    /// spills into, and one scale byte per block.
    pub fn bytes(&self, elems: u64) -> u64 {
        let bits = elems * self.bits as u64;
        let scales = if self.block == 0 {
            0
        } else {
            div_ceil(elems, self.block as u64)
        };
        bits / 8 + u64::from(bits % 8 != 0) + scales
    }

    /// Bytes `rows` rows of `k` elements occupy, each row carrying its own
    /// scales — the layout a tiled operand actually streams.
    pub fn rows_bytes(&self, rows: u64, k: u64) -> u64 {
        let bits = rows * k * self.bits as u64;
        let scales = if self.block == 0 {
            0
        } else {
            rows * div_ceil(k, self.block as u64)
        };
        bits / 8 + u64::from(bits % 8 != 0) + scales
    }
}

/// The widths one run uses: the three operands plus the accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperandWidths {
    pub act: ElemWidth,
    pub weight: ElemWidth,
    /// Width of the result written back to `C`.
    pub result: ElemWidth,
    /// Width of the accumulator itself; split-K partials use it.
    pub acc: ElemWidth,
}

fn div_ceil(a: u64, b: u64) -> u64 {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// A PE datapath: the element types of the activation, weight and accumulator.
///
/// Named variants cover the common cases; [`Datapath::Custom`] lets the three
/// types be chosen independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Datapath {
    /// All operands fp32.
    Fp32,
    /// fp16 activations and weights, f32 accumulator.
    Fp16,
    /// int8 activations and weights, i32 accumulator.
    Int8,
    /// **fp16 activations × int4 weights → f32 accumulator** (quantised
    /// decode).
    Fp16xInt4,
    /// int8 activations × int4 weights → i32 accumulator.
    Int8xInt4,
    /// Fully custom: `(activation, weight, accumulator)`.
    Custom(ElemType, ElemType, ElemType),
}

impl Datapath {
    pub fn act(self) -> ElemType {
        match self {
            Datapath::Fp32 => ElemType::Fp32,
            Datapath::Fp16 => ElemType::Fp16,
            Datapath::Int8 => ElemType::Int8,
            Datapath::Fp16xInt4 => ElemType::Fp16,
            Datapath::Int8xInt4 => ElemType::Int8,
            Datapath::Custom(a, _, _) => a,
        }
    }

    pub fn weight(self) -> ElemType {
        match self {
            Datapath::Fp32 => ElemType::Fp32,
            Datapath::Fp16 => ElemType::Fp16,
            Datapath::Int8 => ElemType::Int8,
            Datapath::Fp16xInt4 => ElemType::Int4,
            Datapath::Int8xInt4 => ElemType::Int4,
            Datapath::Custom(_, w, _) => w,
        }
    }

    pub fn acc(self) -> ElemType {
        match self {
            Datapath::Fp32 => ElemType::Fp32,
            Datapath::Fp16 => ElemType::Fp32,
            Datapath::Int8 => ElemType::Int32,
            Datapath::Fp16xInt4 => ElemType::Fp32,
            Datapath::Int8xInt4 => ElemType::Int32,
            Datapath::Custom(_, _, a) => a,
        }
    }

    /// Widths in bits for `(activation, weight, accumulator)`.
    pub fn bits(self) -> (u32, u32, u32) {
        (self.act().bits(), self.weight().bits(), self.acc().bits())
    }

    /// Activation element width in bytes (may be fractional, e.g. int4 = 0.5).
    pub fn act_bytes(self) -> f64 {
        self.act().bits() as f64 / 8.0
    }
    pub fn weight_bytes(self) -> f64 {
        self.weight().bits() as f64 / 8.0
    }
    pub fn acc_bytes(self) -> f64 {
        self.acc().bits() as f64 / 8.0
    }

    /// The three element types, in `(activation, weight, accumulator)` order.
    pub fn elems(self) -> (ElemType, ElemType, ElemType) {
        (self.act(), self.weight(), self.acc())
    }

    /// Canonical name, e.g. `fp16xint4` or `fp4-e2m1:fp8-e5m2:fp32`.
    pub fn name(self) -> String {
        match self {
            Datapath::Custom(a, w, c) => format!("{}:{}:{}", a.name(), w.name(), c.name()),
            Datapath::Fp32 => "fp32".to_string(),
            Datapath::Fp16 => "fp16".to_string(),
            Datapath::Int8 => "int8".to_string(),
            Datapath::Fp16xInt4 => "fp16xint4".to_string(),
            Datapath::Int8xInt4 => "int8xint4".to_string(),
        }
    }
}

impl Default for Datapath {
    fn default() -> Self {
        Datapath::Fp32
    }
}

impl FromStr for Datapath {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        // Named variants first: `fp16xint4` would otherwise look like a
        // three-part mix and split on the `x`.
        let named = match s.as_str() {
            "fp32" | "f32" => Some(Datapath::Fp32),
            "fp16" | "f16" => Some(Datapath::Fp16),
            "int8" | "i8" => Some(Datapath::Int8),
            "fp16xint4" | "f16xi4" | "fp16-int4" => Some(Datapath::Fp16xInt4),
            "int8xint4" | "i8xi4" | "int8-int4" => Some(Datapath::Int8xInt4),
            _ => None,
        };
        if let Some(dp) = named {
            return Ok(dp);
        }

        // Three independent types: `act:weight:acc`. A colon is the explicit
        // separator; without one, the legacy `a-w-c` / `axwxc` forms are tried.
        let parts: Vec<&str> = if s.contains(':') {
            s.split(':').collect()
        } else {
            s.split('x').collect()
        };
        if parts.len() == 3 {
            return Ok(Datapath::Custom(
                ElemType::from_str(parts[0])?,
                ElemType::from_str(parts[1])?,
                ElemType::from_str(parts[2])?,
            ));
        }

        // A single MX element format: both operands use it and the accumulator
        // stays fp32, which is what an MX core or a quantised array runs.
        let elem = ElemType::from_str(&s)?;
        if elem.is_mx() {
            return Ok(Datapath::Custom(elem, elem, ElemType::Fp32));
        }
        Err(format!("unknown datapath: {s}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16xint4_widths() {
        let (a, w, c) = Datapath::Fp16xInt4.bits();
        assert_eq!((a, w, c), (16, 4, 32));
        assert!((Datapath::Fp16xInt4.weight_bytes() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn custom_three_types() {
        let dp = Datapath::from_str("bf16:int4:fp32").unwrap();
        assert_eq!(dp.act(), ElemType::Bf16);
        assert_eq!(dp.weight(), ElemType::Int4);
        assert_eq!(dp.acc(), ElemType::Fp32);
    }

    #[test]
    fn round_trip_names() {
        for &dp in &[
            Datapath::Fp32,
            Datapath::Fp16,
            Datapath::Int8,
            Datapath::Fp16xInt4,
            Datapath::Int8xInt4,
            Datapath::Custom(ElemType::Fp4E2M1, ElemType::Fp8E5M2, ElemType::Fp32),
        ] {
            assert_eq!(Datapath::from_str(&dp.name()).unwrap(), dp);
        }
    }

    #[test]
    fn mx_element_formats_parse_and_keep_their_widths() {
        for (name, elem, bits, wire) in [
            ("fp8", ElemType::Fp8E5M2, 8, 8),
            ("FP8ALT", ElemType::Fp8E4M3, 8, 8),
            ("fp6", ElemType::Fp6E3M2, 6, 8),
            ("fp6alt", ElemType::Fp6E2M3, 6, 8),
            ("FP4", ElemType::Fp4E2M1, 4, 4),
        ] {
            let parsed = ElemType::from_str(name).unwrap();
            assert_eq!(parsed, elem);
            assert_eq!((parsed.bits(), parsed.wire_bits()), (bits, wire));
            assert!(parsed.is_mx());
            // The name round-trips through the canonical spelling.
            assert_eq!(ElemType::from_str(parsed.name()).unwrap(), parsed);
        }
        assert!(!ElemType::Int8.is_mx());
        assert_eq!(ElemType::Int8.wire_bits(), 8);
    }

    #[test]
    fn mx_formats_are_datapaths_too() {
        // A single format applies to both operands, accumulating in fp32.
        let dp = Datapath::from_str("fp4-e2m1").unwrap();
        assert_eq!(
            dp,
            Datapath::Custom(ElemType::Fp4E2M1, ElemType::Fp4E2M1, ElemType::Fp32)
        );
        // Mixed formats stay expressible, e.g. fp4 weights with fp8 activations.
        let dp = Datapath::from_str("fp8-e4m3:fp4-e2m1:fp32").unwrap();
        assert_eq!(dp.weight(), ElemType::Fp4E2M1);
        assert_eq!(dp.act(), ElemType::Fp8E4M3);
    }

    #[test]
    fn plain_widths_are_unchanged_by_the_block() {
        // A non-MX format never carries scales, whatever block was asked for.
        let w = ElemWidth::of(ElemType::Int4, 32);
        assert_eq!(w.block, 0);
        assert_eq!(w.bytes(130), 65);
        assert_eq!(w.line(128, 512), 1);
        assert_eq!(w.addr(128), 64);
    }

    #[test]
    fn mx_widths_add_one_scale_byte_per_block() {
        let w = ElemWidth::of(ElemType::Fp4E2M1, 32);
        // 32 elements = 16 B of data + 1 B scale; the second block follows.
        assert_eq!(w.bytes(32), 17);
        assert_eq!(w.bit_offset(32), 32 * 4 + 8);
        assert_eq!(w.bytes(33), 19);
        // A row-oriented operand pays one scale per row per block.
        assert_eq!(w.rows_bytes(4, 32), 4 * 17);
        // FP6 keeps a byte per element on the wire.
        let w6 = ElemWidth::of(ElemType::Fp6E3M2, 32);
        assert_eq!(w6.bits, 8);
        assert_eq!(w6.bytes(32), 33);
    }
}
