//! 2-D convolution, lowered to GEMM through im2col.

use super::Gemm;

/// A 2-D convolution.
#[derive(Debug, Clone, Copy)]
pub struct Conv2d {
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Input channels.
    pub c: usize,
    /// Output channels.
    pub k: usize,
    /// Kernel height.
    pub r: usize,
    /// Kernel width.
    pub s: usize,
    pub stride: usize,
    pub padding: usize,
}

impl Conv2d {
    /// Output spatial dimensions `(out_h, out_w)`.
    pub fn output_dims(&self) -> (usize, usize) {
        let out_h = (self.h + 2 * self.padding - self.r) / self.stride + 1;
        let out_w = (self.w + 2 * self.padding - self.s) / self.stride + 1;
        (out_h, out_w)
    }

    /// Lower to the equivalent GEMM: `M = out_h*out_w`, `N = K`, `K = C*R*S`.
    pub fn to_gemm(&self) -> Gemm {
        let (out_h, out_w) = self.output_dims();
        Gemm::new(out_h * out_w, self.k, self.c * self.r * self.s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_lowering_matches_im2col() {
        let conv = Conv2d {
            h: 56,
            w: 56,
            c: 64,
            k: 64,
            r: 3,
            s: 3,
            stride: 1,
            padding: 1,
        };
        assert_eq!(conv.output_dims(), (56, 56));
        let g = conv.to_gemm();
        assert_eq!(g.m, 56 * 56);
        assert_eq!(g.n, 64);
        assert_eq!(g.k, 64 * 3 * 3);
    }
}
