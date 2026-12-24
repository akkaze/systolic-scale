//! PE datapath / precision configuration.
//!
//! The three operand types — **activation**, **weight** and **accumulator** —
//! are independent, so mixed-precision datapaths such as **fp16 × int4 → f32**
//! (the common quantised-LLM decode path) are expressible. The datapath is the
//! single source of truth for element widths; the timing model derives cache
//! line occupancy and DRAM traffic from it.

use std::str::FromStr;

/// Width of one operand element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    Fp32,
    Fp16,
    /// Brain float 16 (same width as f16, different exponent/mantissa split).
    Bf16,
    Int32,
    Int8,
    /// Signed 4-bit integer (two per byte).
    Int4,
}

impl ElemType {
    /// Width in bits.
    pub fn bits(self) -> u32 {
        match self {
            ElemType::Fp32 | ElemType::Int32 => 32,
            ElemType::Fp16 | ElemType::Bf16 => 16,
            ElemType::Int8 => 8,
            ElemType::Int4 => 4,
        }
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
        }
    }
}

impl FromStr for ElemType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(ElemType::Fp32),
            "fp16" | "f16" => Ok(ElemType::Fp16),
            "bf16" => Ok(ElemType::Bf16),
            "int32" | "i32" => Ok(ElemType::Int32),
            "int8" | "i8" => Ok(ElemType::Int8),
            "int4" | "i4" => Ok(ElemType::Int4),
            other => Err(format!("unknown element type: {other}")),
        }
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

    /// Canonical name, e.g. `fp16xint4`.
    pub fn name(self) -> String {
        match self {
            Datapath::Custom(a, w, c) => format!("{}x{}->{}", a.name(), w.name(), c.name()),
            other => match other {
                Datapath::Fp32 => "fp32",
                Datapath::Fp16 => "fp16",
                Datapath::Int8 => "int8",
                Datapath::Fp16xInt4 => "fp16xint4",
                Datapath::Int8xInt4 => "int8xint4",
                Datapath::Custom(..) => unreachable!(),
            }
            .to_string(),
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
        let s = s.to_ascii_lowercase();
        Ok(match s.as_str() {
            "fp32" | "f32" => Datapath::Fp32,
            "fp16" | "f16" => Datapath::Fp16,
            "int8" | "i8" => Datapath::Int8,
            "fp16xint4" | "f16xi4" | "fp16-int4" => Datapath::Fp16xInt4,
            "int8xint4" | "i8xi4" | "int8-int4" => Datapath::Int8xInt4,
            other => {
                // "a:w:c" custom form, e.g. "fp16:int4:fp32"
                let parts: Vec<&str> = other.split(['x', '-', ':']).collect();
                if parts.len() == 3 {
                    Datapath::Custom(
                        ElemType::from_str(parts[0])?,
                        ElemType::from_str(parts[1])?,
                        ElemType::from_str(parts[2])?,
                    )
                } else {
                    return Err(format!("unknown datapath: {s}"));
                }
            }
        })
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
        ] {
            assert_eq!(Datapath::from_str(&dp.name()).unwrap(), dp);
        }
    }
}
