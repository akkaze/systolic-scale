//! Functional GEMM using the [`Arithmetic`] trait.
//!
//! The timing model in `tensorcore_sim` only counts MACs; it never executes
//! them. The [`Arithmetic`] / [`Pe`] abstraction is the functional counterpart:
//! it lets you actually compute `C = A * B` and, crucially, plug in
//! **mixed-precision** datapaths such as fp16 activations × int4 weights.
//!
//! Run with:
//! ```text
//! cargo run --example functional_gemm
//! ```

use tensorcore_sim::sim::{dot, gemm, Fp16, Fp16xInt4, Fp32, Int8xInt4, Pe, F16, I32, I4};

fn main() {
    println!("=== Homogeneous fp32 GEMM ===");
    // A (2x3), B (3x2)  -> C (2x2)
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let c = gemm::<Fp32>(&a, &b, 2, 3, 2);
    println!("C = {:?}", c); // [[58, 64], [139, 154]]
    assert_eq!(c, vec![58.0, 64.0, 139.0, 154.0]);

    println!("\n=== Mixed precision: fp16 activation x int4 weight ===");
    // Same shapes, but activation is fp16 and weight is int4 (range [-8, 7]).
    let a16 = [
        F16::from_f32(1.0),
        F16::from_f32(2.0),
        F16::from_f32(3.0),
        F16::from_f32(4.0),
        F16::from_f32(5.0),
        F16::from_f32(6.0),
    ];
    // B = [[7, -8], [7, -8], [7, -8]]
    let b4 = [
        I4::new(7),
        I4::new(-8),
        I4::new(7),
        I4::new(-8),
        I4::new(7),
        I4::new(-8),
    ];
    let c = gemm::<Fp16xInt4>(&a16, &b4, 2, 3, 2);
    // C[0,0] = 1*7+2*7+3*7 = 42; C[0,1] = 1*(-8)+2*(-8)+3*(-8) = -48
    println!("C = {:?}", c);
    assert!(c
        .iter()
        .zip([42.0, -48.0, 105.0, -120.0])
        .all(|(&x, e)| (x - e).abs() < 1e-2));

    println!("\n=== Homogeneous fp16 (f32 accumulator) ===");
    let c = gemm::<Fp16>(
        &a16,
        &[
            F16::from_f32(7.0),
            F16::from_f32(8.0),
            F16::from_f32(9.0),
            F16::from_f32(10.0),
            F16::from_f32(11.0),
            F16::from_f32(12.0),
        ],
        2,
        3,
        2,
    );
    println!("C = {:?}", c);
    assert!(c
        .iter()
        .zip([58.0, 64.0, 139.0, 154.0])
        .all(|(&x, e)| (x - e).abs() < 1e-1));

    println!("\n=== Fully quantised: int8 x int4 -> i32 ===");
    let a8 = [1i8, 2, 3, 4, 5, 6];
    let b4 = [
        I4::new(7),
        I4::new(-8),
        I4::new(7),
        I4::new(-8),
        I4::new(7),
        I4::new(-8),
    ];
    let c = gemm::<Int8xInt4>(&a8, &b4, 2, 3, 2);
    // Same weights as the fp16xint4 case, now fully integer.
    println!("C = {:?}", c);
    assert_eq!(c, vec![42, -48, 105, -120]);

    println!("\n=== Single PE dot product ===");
    let a = [1i32, 2, 3, 4];
    let b = [5i32, 6, 7, 8];
    let mut pe = Pe::<I32>::new();
    for (&x, &y) in a.iter().zip(&b) {
        pe.mac(x, y);
    }
    println!("dot = {} (via Pe)", pe.accumulator());
    assert_eq!(pe.accumulator(), dot::<I32>(&a, &b));
    assert_eq!(pe.accumulator(), 70);

    println!("\nAll functional GEMM examples passed.");
}
