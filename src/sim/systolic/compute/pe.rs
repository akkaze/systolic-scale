//! A single processing element, parameterised by its [`Arithmetic`] unit.
//!
//! The timing model in [`crate::sim`] only schedules *which* operand each PE
//! needs on each cycle; it never runs the actual multiply-accumulate. This
//! module provides the functional counterpart: a [`Pe`] that really executes
//! the MAC, plus a [`gemm`] helper that computes `C = A * B` using a grid of
//! PEs. It is used by the examples and can double as a correctness oracle for
//! the demand schedule.
//!
//! Because [`Arithmetic`] allows the activation, weight, product and
//! accumulator to differ, the PE naturally supports mixed precision such as
//! `Fp16 × I4 → f32`.

use super::arithmetic::Arithmetic;

/// One PE: an accumulator plus the ability to do a multiply-accumulate.
#[derive(Debug, Clone, Copy)]
pub struct Pe<A: Arithmetic> {
    acc: A::Acc,
}

impl<A: Arithmetic> Pe<A> {
    /// A PE with its accumulator cleared.
    pub fn new() -> Self {
        Self { acc: A::zero() }
    }

    /// Read the accumulator.
    pub fn accumulator(&self) -> A::Acc {
        self.acc
    }

    /// One multiply-accumulate: `acc += a * b`.
    ///
    /// The activation `a` and weight `b` may have different types; promotion
    /// to the product/accumulator type happens inside [`Arithmetic::mul`].
    pub fn mac(&mut self, a: A::A, b: A::B) {
        self.acc = A::mac(self.acc, a, b);
    }

    /// Reset the accumulator to zero.
    pub fn reset(&mut self) {
        self.acc = A::zero();
    }
}

impl<A: Arithmetic> Default for Pe<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// Functional GEMM: `C = A * B`, where `A` is `m × k` and `B` is `k × n`.
///
/// This is a plain triple loop that drives a grid of [`Pe`]s. It is not a
/// timing-accurate systolic simulation — use [`crate::sim::Simulator`] for
/// that — but it shows how the [`Arithmetic`] trait plugs into the compute
/// model and gives a reference result to check against.
///
/// `A`'s activations are read from `a` (row-major), weights from `b`
/// (row-major); the output element type is the accumulator type `A::Acc`.
pub fn gemm<A: Arithmetic>(a: &[A::A], b: &[A::B], m: usize, k: usize, n: usize) -> Vec<A::Acc>
where
    A::Acc: Default + Copy,
{
    let mut c = vec![A::Acc::default(); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut pe = Pe::<A>::new();
            for p in 0..k {
                pe.mac(a[i * k + p], b[p * n + j]);
            }
            c[i * n + j] = pe.accumulator();
        }
    }
    c
}

/// Dot product of two equal-length slices, using [`Arithmetic::mac`].
pub fn dot<A: Arithmetic>(a: &[A::A], b: &[A::B]) -> A::Acc {
    let mut pe = Pe::<A>::new();
    for (&x, &y) in a.iter().zip(b) {
        pe.mac(x, y);
    }
    pe.accumulator()
}

#[cfg(test)]
mod tests {
    use super::super::arithmetic::{Fp16xInt4, Fp32, Int8xInt4, F16, I32, I4};
    use super::*;

    #[test]
    fn pe_mac_accumulates() {
        let mut pe = Pe::<Fp32>::new();
        pe.mac(2.0, 3.0);
        pe.mac(4.0, 5.0);
        assert_eq!(pe.accumulator(), 26.0);
    }

    #[test]
    fn pe_reset_clears_accumulator() {
        let mut pe = Pe::<I32>::new();
        pe.mac(2, 3);
        assert_eq!(pe.accumulator(), 6);
        pe.reset();
        assert_eq!(pe.accumulator(), 0);
    }

    #[test]
    fn gemm_int_3x2x2() {
        // A = [[1,2],[3,4],[5,6]], B = [[7,8],[9,10]]
        let a = [1i32, 2, 3, 4, 5, 6];
        let b = [7i32, 8, 9, 10];
        let c = gemm::<I32>(&a, &b, 3, 2, 2);
        assert_eq!(c, vec![25, 28, 57, 64, 89, 100]);
    }

    #[test]
    fn gemm_mixed_fp16xint4() {
        // A = [[1.0, 2.0]], B = [[3], [4]]  => C = [[1*3 + 2*4]] = [[11]]
        let a = [F16::from_f32(1.0), F16::from_f32(2.0)];
        let b = [I4::new(3), I4::new(4)];
        let c = gemm::<Fp16xInt4>(&a, &b, 1, 2, 1);
        assert!((c[0] - 11.0).abs() < 1e-2);
    }

    #[test]
    fn gemm_int8xint4() {
        // A = [[1, -2]], B = [[3], [4]] => 1*3 + (-2)*4 = -5
        let a = [1i8, -2];
        let b = [I4::new(3), I4::new(4)];
        let c = gemm::<Int8xInt4>(&a, &b, 1, 2, 1);
        assert_eq!(c[0], -5);
    }

    #[test]
    fn dot_homogeneous() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        assert_eq!(dot::<Fp32>(&a, &b), 32.0);
    }
}
