//! Numeric verification of the functional datapath.
//!
//! The cycle models (`systolic`, `mxcore`, `outer`) never execute a multiply —
//! they count which operand each port needs on each cycle. The numeric side is
//! [`tensorcore_sim::sim::gemm`] / [`dot`] over the [`Arithmetic`] trait, and
//! this file checks that it really computes `C = A · B` against an independent
//! reference.
//!
//! Floating point is **not** bit-comparable with a reference in a different
//! accumulation order: `(a + b) + c != a + (b + c)`. The reference below walks
//! the loops in `k → i → j` order while the PE grid accumulates in `i → j → k`
//! order, so the checks use an error bound proportional to
//! `k · eps · Σ|a·b|` instead of equality. Integer datapaths have no such
//! freedom and are compared exactly.

use tensorcore_sim::sim::{dot, gemm, Fp16, Fp16xInt4, Fp32, Fp64, Int8xInt4, F16, I32, I4};

/// Shapes: square, non-square, GEMV-like, outer-like, a single element and a
/// deep reduction (254 more terms than the usual 16-deep test).
const SHAPES: &[(usize, usize, usize)] = &[
    (1, 1, 1),
    (1, 7, 3),
    (5, 1, 4),
    (3, 4, 2),
    (7, 5, 3),
    (16, 16, 16),
    (33, 17, 9),
    (8, 256, 6),
];

/// xorshift64*: deterministic, dependency-free operand generation.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let unit = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * unit
    }

    /// Uniform integer in `[lo, hi)`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo) as u64) as i64
    }
}

/// Independent reference GEMM in f64, `k → i → j` order.
///
/// Returns the results and, per element, `Σ|a·b|` so the caller can bound the
/// rounding difference instead of demanding bit equality.
fn reference_gemm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut c = vec![0.0f64; m * n];
    let mut magnitude = vec![0.0f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                let prod = av * b[p * n + j];
                c[i * n + j] += prod;
                magnitude[i * n + j] += prod.abs();
            }
        }
    }
    (c, magnitude)
}

/// Assert `got` is within the accumulation-order error bound of `want`.
fn assert_within_rounding(got: f64, want: f64, magnitude: f64, k: usize, eps: f64, context: &str) {
    // Each product rounds once and each addition once, so `k · eps · Σ|a·b|`
    // bounds the difference between two accumulation orders; the factor only
    // leaves room for the elementary-operation count.
    let tol = 2.0 * eps * k as f64 * magnitude + f64::MIN_POSITIVE;
    assert!(
        (got - want).abs() <= tol,
        "{context}: got {got}, reference {want}, |diff| {} > {tol}",
        (got - want).abs()
    );
}

#[test]
fn fp64_matches_reference_in_both_accumulation_orders() {
    let mut rng = Rng::new(0x5eed_0001);
    let eps = f64::EPSILON;
    for &(m, k, n) in SHAPES {
        let a: Vec<f64> = (0..m * k).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let b: Vec<f64> = (0..k * n).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let c = gemm::<Fp64>(&a, &b, m, k, n);
        let (want, magnitude) = reference_gemm(&a, &b, m, k, n);

        // Same order as the reference must agree to the last bit.
        let mut ijp = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                ijp[i * n + j] = acc;
            }
        }
        assert_eq!(c, ijp, "{m}x{k}x{n}: PE grid must be i→j→k order");

        // A different order may differ in the last bits, never more.
        for idx in 0..m * n {
            assert_within_rounding(
                c[idx],
                want[idx],
                magnitude[idx],
                k,
                eps,
                &format!("fp64 {m}x{k}x{n} element {idx}"),
            );
        }
    }
}

#[test]
fn fp32_matches_f64_reference() {
    let mut rng = Rng::new(0x5eed_0002);
    let eps = f64::from(f32::EPSILON);
    for &(m, k, n) in SHAPES {
        let a: Vec<f32> = (0..m * k).map(|_| rng.uniform(-2.0, 2.0) as f32).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.uniform(-2.0, 2.0) as f32).collect();
        let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
        let b64: Vec<f64> = b.iter().map(|&x| x as f64).collect();
        let c = gemm::<Fp32>(&a, &b, m, k, n);
        let (want, magnitude) = reference_gemm(&a64, &b64, m, k, n);
        for idx in 0..m * n {
            assert_within_rounding(
                c[idx] as f64,
                want[idx],
                magnitude[idx],
                k,
                eps,
                &format!("fp32 {m}x{k}x{n} element {idx}"),
            );
        }
    }
}

#[test]
fn fp16_operands_accumulate_in_f32() {
    let mut rng = Rng::new(0x5eed_0003);
    let eps = f64::from(f32::EPSILON);
    for &(m, k, n) in SHAPES {
        let a: Vec<F16> = (0..m * k)
            .map(|_| F16::from_f32(rng.uniform(-2.0, 2.0) as f32))
            .collect();
        let b: Vec<F16> = (0..k * n)
            .map(|_| F16::from_f32(rng.uniform(-2.0, 2.0) as f32))
            .collect();
        // The reference uses the values the datapath actually sees.
        let a64: Vec<f64> = a.iter().map(|&x| x.to_f32() as f64).collect();
        let b64: Vec<f64> = b.iter().map(|&x| x.to_f32() as f64).collect();
        let c = gemm::<Fp16>(&a, &b, m, k, n);
        let (want, magnitude) = reference_gemm(&a64, &b64, m, k, n);
        for idx in 0..m * n {
            assert_within_rounding(
                c[idx] as f64,
                want[idx],
                magnitude[idx],
                k,
                eps,
                &format!("fp16 {m}x{k}x{n} element {idx}"),
            );
        }
    }
}

#[test]
fn fp16_activations_with_int4_weights() {
    let mut rng = Rng::new(0x5eed_0004);
    let eps = f64::from(f32::EPSILON);
    for &(m, k, n) in SHAPES {
        let a: Vec<F16> = (0..m * k)
            .map(|_| F16::from_f32(rng.uniform(-2.0, 2.0) as f32))
            .collect();
        let b: Vec<I4> = (0..k * n)
            .map(|_| I4::new(rng.range(-8, 8) as i8))
            .collect();
        let a64: Vec<f64> = a.iter().map(|&x| x.to_f32() as f64).collect();
        let b64: Vec<f64> = b.iter().map(|&x| x.to_i32() as f64).collect();
        let c = gemm::<Fp16xInt4>(&a, &b, m, k, n);
        let (want, magnitude) = reference_gemm(&a64, &b64, m, k, n);
        for idx in 0..m * n {
            assert_within_rounding(
                c[idx] as f64,
                want[idx],
                magnitude[idx],
                k,
                eps,
                &format!("fp16xint4 {m}x{k}x{n} element {idx}"),
            );
        }
    }
}

#[test]
fn integer_datapaths_are_exact() {
    let mut rng = Rng::new(0x5eed_0005);
    for &(m, k, n) in SHAPES {
        let ai32: Vec<i32> = (0..m * k).map(|_| rng.range(-50, 50) as i32).collect();
        let bi32: Vec<i32> = (0..k * n).map(|_| rng.range(-50, 50) as i32).collect();
        let c = gemm::<I32>(&ai32, &bi32, m, k, n);
        for i in 0..m {
            for j in 0..n {
                let want: i32 = (0..k).map(|p| ai32[i * k + p] * bi32[p * n + j]).sum();
                assert_eq!(c[i * n + j], want, "i32 {m}x{k}x{n} ({i},{j})");
            }
        }

        let ai8: Vec<i8> = (0..m * k).map(|_| rng.range(-100, 100) as i8).collect();
        let b4: Vec<I4> = (0..k * n)
            .map(|_| I4::new(rng.range(-8, 8) as i8))
            .collect();
        let c = gemm::<Int8xInt4>(&ai8, &b4, m, k, n);
        for i in 0..m {
            for j in 0..n {
                let want: i32 = (0..k)
                    .map(|p| ai8[i * k + p] as i32 * b4[p * n + j].to_i32())
                    .sum();
                assert_eq!(c[i * n + j], want, "int8xint4 {m}x{k}x{n} ({i},{j})");
            }
        }
    }
}

#[test]
fn dot_agrees_with_the_gemm_grid() {
    let mut rng = Rng::new(0x5eed_0006);
    for &(m, k, n) in SHAPES {
        let a: Vec<f64> = (0..m * k).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let b: Vec<f64> = (0..k * n).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let c = gemm::<Fp64>(&a, &b, m, k, n);
        for i in 0..m {
            for j in 0..n {
                let column: Vec<f64> = (0..k).map(|p| b[p * n + j]).collect();
                let row = &a[i * k..(i + 1) * k];
                assert_eq!(dot::<Fp64>(row, &column), c[i * n + j]);
            }
        }
    }
}

#[test]
fn fp16_decoding_matches_the_ieee_definition_for_every_pattern() {
    for bits in 0u32..=0xffff {
        let bits = bits as u16;
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = (bits >> 10) & 0x1f;
        let mant = bits & 0x3ff;
        let value = F16(bits).to_f32();

        assert_eq!(
            value.is_sign_negative(),
            bits & 0x8000 != 0,
            "sign of f16 0x{bits:04x}"
        );
        if exp == 0x1f {
            if mant == 0 {
                assert!(value.is_infinite(), "f16 0x{bits:04x} should be infinite");
            } else {
                assert!(value.is_nan(), "f16 0x{bits:04x} should be NaN");
            }
            continue;
        }
        let want = if exp == 0 {
            sign * (mant as f64) * 2f64.powi(-24)
        } else {
            sign * (1.0 + mant as f64 / 1024.0) * 2f64.powi(exp as i32 - 15)
        };
        assert_eq!(
            value as f64, want,
            "f16 0x{bits:04x} decoded to {value}, expected {want}"
        );
    }
}

#[test]
fn fp16_encoding_rounds_to_nearest_and_ties_to_even() {
    let mut rng = Rng::new(0x5eed_0007);
    for _ in 0..20_000 {
        let magnitude = rng.uniform(2f64.powi(-14), 60_000.0);
        let x = (if rng.range(0, 2) == 0 {
            magnitude
        } else {
            -magnitude
        }) as f32;
        let h = F16::from_f32(x);
        let sign = h.0 & 0x8000;
        let mag = h.0 & 0x7fff;
        let value = h.to_f32() as f64;

        assert!(value.is_finite(), "{x} encoded to a non-finite half");
        // The chosen half must be at least as close as either neighbour.
        let up = F16(sign | (mag + 1)).to_f32() as f64;
        let down = F16(sign | (mag.wrapping_sub(1))).to_f32() as f64;
        let err = (value - x as f64).abs();
        assert!(
            err <= (up - x as f64).abs() && err <= (down - x as f64).abs(),
            "{x} -> {value} is not the nearest half"
        );
    }

    // Exact halfway cases: 1 + 2^-11 sits between mantissas 0 and 1, and
    // 1 + 3·2^-11 between 1 and 2. Both must round to the even mantissa.
    assert_eq!(F16::from_f32(1.0 + 2f32.powi(-11)).0, 0x3c00);
    assert_eq!(F16::from_f32(1.0 + 3.0 * 2f32.powi(-11)).0, 0x3c02);

    // Denormal, signed zero and overflow edges.
    assert_eq!(F16::from_f32(2f32.powi(-24)).to_f32(), 2f32.powi(-24));
    assert_eq!(F16::from_f32(-0.0).0, 0x8000);
    assert!(F16::from_f32(70_000.0).to_f32().is_infinite());
}
