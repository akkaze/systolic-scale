//! Arithmetic operations of a processing element, with **mixed-precision**
//! support.
//!
//! A systolic PE is a multiply-accumulate unit. In modern accelerators the two
//! operands often have different widths — for example **fp16 activations ×
//! int4 weights** in quantised LLM inference — and the product is accumulated
//! in a wider type (f32 / i32) to avoid overflow. This trait captures that
//! contract with four independent associated types:
//!
//! | Type   | Meaning                              | Example (fp16×int4) |
//! |--------|--------------------------------------|---------------------|
//! | `A`    | activation operand                   | `Fp16`              |
//! | `B`    | weight operand                       | `I4`                |
//! | `Prod` | product of `a * b`                   | `f32`               |
//! | `Acc`  | accumulator                          | `f32`               |
//!
//! The timing model in [`crate::sim`] never executes the MAC numerically — it
//! only counts useful MACs — but the trait documents the PE's contract and is
//! used by [`super::pe`] and the examples. Implementors provide
//! [`zero`](Arithmetic::zero), [`mul`](Arithmetic::mul) and
//! [`add`](Arithmetic::add); [`mac`](Arithmetic::mac) has a default body.

// ---------------------------------------------------------------------------
// Low-precision element types
// ---------------------------------------------------------------------------

use crate::config::MxFormat;

/// IEEE 754 binary16 (half precision), stored as its raw bit pattern.
///
/// Only conversion to/from `f32` is needed here because the mixed-precision
/// multiplies promote to `f32` before doing the arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

/// Shift `x` right by `n` bits, rounding to nearest even.
fn round_shift_right(x: u32, n: u32) -> u32 {
    if n == 0 {
        return x;
    }
    let half = 1u32 << (n - 1);
    let mask = (1u32 << n) - 1;
    let dropped = x & mask;
    let kept = x >> n;
    if dropped > half || (dropped == half && (kept & 1) == 1) {
        kept + 1
    } else {
        kept
    }
}

impl F16 {
    /// Convert an `f32` to the nearest `f16`, rounding ties to even.
    pub fn from_f32(x: f32) -> Self {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp32 = ((bits >> 23) & 0xff) as i32;
        let mant32 = bits & 0x7f_ffff;

        if exp32 == 0xff {
            return F16(sign | 0x7c00 | if mant32 != 0 { 0x200 } else { 0 });
        }
        if exp32 == 0 && mant32 == 0 {
            return F16(sign); // ±0
        }

        // Full 24-bit significand: implicit 1 . mant32
        let signif = (1u32 << 23) | mant32;
        let new_exp = exp32 - 127 + 15; // biased f16 exponent

        if new_exp >= 0x1f {
            return F16(sign | 0x7c00); // overflow -> inf
        }

        if new_exp <= 0 {
            // Denormal: significand shifts right by (14 - new_exp) so the
            // implicit 1 lands below the mantissa field.
            let shift = (14 - new_exp) as u32;
            if shift >= 24 {
                return F16(sign); // underflow -> zero
            }
            return F16(sign | (round_shift_right(signif, shift) as u16));
        }

        // Normal: keep 10 mantissa bits, shift the 24-bit significand by 13.
        let rounded = round_shift_right(signif, 13);
        let (mant10, exp_adj) = if rounded >= (1 << 11) {
            (rounded >> 1, new_exp + 1)
        } else {
            (rounded, new_exp)
        };
        if exp_adj >= 0x1f {
            return F16(sign | 0x7c00); // overflow after rounding
        }
        F16(sign | ((exp_adj as u16) << 10) | (mant10 as u16 & 0x3ff))
    }

    /// Convert to `f32`.
    pub fn to_f32(self) -> f32 {
        let bits = self.0;
        let sign = (bits & 0x8000) as u32;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let mant = (bits & 0x3ff) as u32;

        let (e, m) = if exp == 0 {
            if mant == 0 {
                (0, 0)
            } else {
                // Denormal: value = mant * 2^-24. Renormalise to 1.m * 2^(e-127).
                let p = 31 - mant.leading_zeros(); // highest set bit, 0..9
                let exp_f32 = (p as i32) - 24 + 127;
                let mant_f32 = (mant << (23 - p)) & 0x7f_ffff;
                (exp_f32 as u32, mant_f32)
            }
        } else if exp == 0x1f {
            (0xff, mant << 13) // inf / nan
        } else {
            (exp + 112, mant << 13) // exp - 15 + 127 == exp + 112, exp in 1..30
        };

        f32::from_bits((sign << 16) | (e << 23) | m)
    }
}

/// A signed 4-bit integer, stored sign-extended in an `i8`.
///
/// Quantised weights are commonly packed two per byte; this newtype represents
/// one unpacked nibble in the range `[-8, 7]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct I4(pub i8);

impl I4 {
    /// Wrap an `i8`, clamping it to the `[-8, 7]` range.
    pub fn new(x: i8) -> Self {
        I4(x.clamp(-8, 7))
    }

    /// Sign-extend to `i32`.
    pub fn to_i32(self) -> i32 {
        self.0 as i32
    }

    /// Promote to `f32` (used by f16×int4 multipliers).
    pub fn to_f32(self) -> f32 {
        self.0 as f32
    }
}

impl From<i8> for I4 {
    fn from(x: i8) -> Self {
        I4::new(x)
    }
}

// ---------------------------------------------------------------------------
// The trait
// ---------------------------------------------------------------------------

/// The arithmetic a single PE can perform.
///
/// All four associated types are independent so mixed-precision multiplies
/// (e.g. [`Fp16`] × [`I4`] → `f32` accumulate) can be expressed.
pub trait Arithmetic {
    /// Activation operand type.
    type A: Copy;
    /// Weight operand type.
    type B: Copy;
    /// Product type of `a * b`.
    type Prod: Copy;
    /// Accumulator type.
    type Acc: Copy;

    /// Additive identity for the accumulator.
    fn zero() -> Self::Acc;

    /// Multiply an activation by a weight, producing a product.
    fn mul(a: Self::A, b: Self::B) -> Self::Prod;

    /// Add a product into the accumulator.
    fn add(acc: Self::Acc, prod: Self::Prod) -> Self::Acc;

    /// Multiply-accumulate: `acc += a * b`.
    fn mac(acc: Self::Acc, a: Self::A, b: Self::B) -> Self::Acc {
        Self::add(acc, Self::mul(a, b))
    }
}

// ---------------------------------------------------------------------------
// Homogeneous implementations
// ---------------------------------------------------------------------------

/// fp32 PE: both operands f32, product and accumulator f32.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp32;

impl Arithmetic for Fp32 {
    type A = f32;
    type B = f32;
    type Prod = f32;
    type Acc = f32;
    fn zero() -> f32 {
        0.0
    }
    fn mul(a: f32, b: f32) -> f32 {
        a * b
    }
    fn add(acc: f32, prod: f32) -> f32 {
        acc + prod
    }
}

/// fp64 PE.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp64;

impl Arithmetic for Fp64 {
    type A = f64;
    type B = f64;
    type Prod = f64;
    type Acc = f64;
    fn zero() -> f64 {
        0.0
    }
    fn mul(a: f64, b: f64) -> f64 {
        a * b
    }
    fn add(acc: f64, prod: f64) -> f64 {
        acc + prod
    }
}

/// i32 PE (homogeneous integer).
#[derive(Debug, Clone, Copy, Default)]
pub struct I32;

impl Arithmetic for I32 {
    type A = i32;
    type B = i32;
    type Prod = i32;
    type Acc = i32;
    fn zero() -> i32 {
        0
    }
    fn mul(a: i32, b: i32) -> i32 {
        a.wrapping_mul(b)
    }
    fn add(acc: i32, prod: i32) -> i32 {
        acc.wrapping_add(prod)
    }
}

// ---------------------------------------------------------------------------
// Mixed-precision implementations
// ---------------------------------------------------------------------------

/// fp16 activations × fp16 weights, product and accumulator in f32.
///
/// Standard fp16 training/inference datapath: the wider f32 accumulator avoids
/// precision loss during reduction.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp16;

impl Arithmetic for Fp16 {
    type A = F16;
    type B = F16;
    type Prod = f32;
    type Acc = f32;

    fn zero() -> f32 {
        0.0
    }
    fn mul(a: F16, b: F16) -> f32 {
        a.to_f32() * b.to_f32()
    }
    fn add(acc: f32, prod: f32) -> f32 {
        acc + prod
    }
}

/// fp16 activations × int4 weights, product and accumulator in f32.
///
/// This models the common quantised-decode datapath: the int4 weight nibble is
/// sign-extended and the fp16 activation is promoted to f32 before the
/// multiply. (Per-channel dequantisation scaling is applied outside this trait;
/// here the nibble is treated as a raw signed value.)
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp16xInt4;

impl Arithmetic for Fp16xInt4 {
    type A = F16;
    type B = I4;
    type Prod = f32;
    type Acc = f32;

    fn zero() -> f32 {
        0.0
    }
    fn mul(a: F16, b: I4) -> f32 {
        a.to_f32() * b.to_f32()
    }
    fn add(acc: f32, prod: f32) -> f32 {
        acc + prod
    }
}

/// int8 activations × int4 weights, product and accumulator in i32.
///
/// Fully-quantised integer datapath; both operands are sign-extended to i32
/// before the multiply.
#[derive(Debug, Clone, Copy, Default)]
pub struct Int8xInt4;

impl Arithmetic for Int8xInt4 {
    type A = i8;
    type B = I4;
    type Prod = i32;
    type Acc = i32;

    fn zero() -> i32 {
        0
    }
    fn mul(a: i8, b: I4) -> i32 {
        (a as i32).wrapping_mul(b.to_i32())
    }
    fn add(acc: i32, prod: i32) -> i32 {
        acc.wrapping_add(prod)
    }
}

// ---------------------------------------------------------------------------
// Microscaling
// ---------------------------------------------------------------------------

/// One microscaling element: its format, the raw code and the `E8M0` scale of
/// the block it belongs to.
///
/// The block scale is decoded together with the element, so `value()` is the
/// number the multiplier actually sees. Any family that streams such operands —
/// a systolic array, a broadcast outer-product engine or an MX core — can be
/// checked numerically through it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MxElem {
    /// Element format, which fixes the exponent/mantissa split.
    pub format: MxFormat,
    /// Raw element code, `format.bits()` wide.
    pub bits: u8,
    /// `E8M0` scale byte shared by the block.
    pub scale: u8,
}

impl MxElem {
    pub fn new(format: MxFormat, bits: u8, scale: u8) -> Self {
        Self {
            format,
            bits,
            scale,
        }
    }

    /// The element value after applying its block scale, in `f32`.
    pub fn value(self) -> f32 {
        self.format.decode_value(self.bits, self.scale) as f32
    }
}

/// Microscaling PE: both operands are MX elements and the product is
/// accumulated in `f32`.
///
/// A dot product applies one scale per block, `sᴀ·sʙ·Σ aₑbₑ`; multiplying each
/// element by its own block scale and summing gives exactly that, because every
/// element of a block shares the scale.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mx;

impl Arithmetic for Mx {
    type A = MxElem;
    type B = MxElem;
    type Prod = f32;
    type Acc = f32;

    fn zero() -> f32 {
        0.0
    }
    fn mul(a: MxElem, b: MxElem) -> f32 {
        a.value() * b.value()
    }
    fn add(acc: f32, prod: f32) -> f32 {
        acc + prod
    }
}

#[cfg(test)]
mod tests {
    use super::super::pe::{dot, gemm};
    use super::*;

    #[test]
    fn fp16_round_trip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 3.14, 1e-3, 1e4, -2.5] {
            let h = F16::from_f32(v);
            let back = h.to_f32();
            assert!(
                (back - v).abs() / v.abs().max(1e-6) < 1e-2,
                "f16 {v} -> {back}"
            );
        }
    }

    #[test]
    fn fp16_extremes() {
        assert_eq!(F16::from_f32(f32::INFINITY).to_f32(), f32::INFINITY);
        assert_eq!(F16::from_f32(0.0).to_f32(), 0.0);
    }

    #[test]
    fn i4_clamps() {
        assert_eq!(I4::new(127).0, 7);
        assert_eq!(I4::new(-128).0, -8);
        assert_eq!(I4::new(3).0, 3);
    }

    #[test]
    fn fp32_mac_matches_definition() {
        let acc = Fp32::mac(1.0, 2.0, 3.0);
        assert_eq!(acc, 7.0);
    }

    #[test]
    fn fp16xint4_mixed_precision_mac() {
        // acc += F16(2.0) * I4(-3)  =>  0 + (-6)
        let a = F16::from_f32(2.0);
        let b = I4::new(-3);
        let acc = Fp16xInt4::mac(0.0, a, b);
        assert!((acc - (-6.0)).abs() < 1e-3);
    }

    #[test]
    fn int8xint4_mac() {
        // acc += (i8)(-2) * I4(7)  =>  -14
        let acc = Int8xInt4::mac(0, -2i8, I4::new(7));
        assert_eq!(acc, -14);
    }

    #[test]
    fn mixed_accumulator_is_wider() {
        // Repeated macs must not overflow the i8 inputs; accumulator is i32.
        let mut acc = Int8xInt4::zero();
        for _ in 0..1000 {
            acc = Int8xInt4::mac(acc, 7i8, I4::new(7));
        }
        assert_eq!(acc, 7 * 7 * 1000);
    }

    #[test]
    fn mx_elements_decode_their_block_scale() {
        // FP4 E2M1 code 0x7 is 6.0, and scale 0x7f is 2^0 while 0x81 is 2^2.
        let e = MxElem::new(MxFormat::Fp4E2M1, 0x07, 0x7f);
        assert_eq!(e.value(), 6.0);
        assert_eq!(MxElem::new(MxFormat::Fp4E2M1, 0x07, 0x81).value(), 24.0);
        // The same bits in a format that keeps no infinity are still finite.
        assert_eq!(MxElem::new(MxFormat::Fp6E3M2, 0x1f, 0x7f).value(), 28.0);
    }

    #[test]
    fn mx_dot_product_is_one_scale_per_block() {
        // Every FP4 code 0..16 against itself: the positive half sums to
        // 0 + 0.25 + 1 + 2.25 + 4 + 9 + 16 + 36 = 68.5, and the negative half
        // squares to the same, so a block at 2^0 dots to 137.0 exactly.
        let block: Vec<MxElem> = (0u8..16)
            .map(|bits| MxElem::new(MxFormat::Fp4E2M1, bits, 0x7f))
            .collect();
        assert_eq!(dot::<Mx>(&block, &block), 137.0);
        // At 2^2 per operand the product grows by 2^4.
        let scaled: Vec<MxElem> = (0u8..16)
            .map(|bits| MxElem::new(MxFormat::Fp4E2M1, bits, 0x81))
            .collect();
        assert_eq!(dot::<Mx>(&scaled, &scaled), 137.0 * 16.0);
    }

    #[test]
    fn mx_gemm_mixes_formats_and_accumulates_in_f32() {
        // A = [[6.0 (fp4 0x7), 1.0 (fp8 0x3c)]], B = [[1.5 (fp4 0x3)], [1.0]].
        let a = [
            MxElem::new(MxFormat::Fp4E2M1, 0x07, 0x7f),
            MxElem::new(MxFormat::Fp8E5M2, 0x3c, 0x7f),
        ];
        let b = [
            MxElem::new(MxFormat::Fp4E2M1, 0x03, 0x7f),
            MxElem::new(MxFormat::Fp8E5M2, 0x3c, 0x7f),
        ];
        let c = gemm::<Mx>(&a, &b, 1, 2, 1);
        assert_eq!(c, vec![10.0]);
    }
}
