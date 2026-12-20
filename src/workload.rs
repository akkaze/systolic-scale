//! Workload descriptions (GEMM and convolution lowered to GEMM).

/// A dense matrix multiply `C[M,N] += A[M,K] * B[K,N]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl Gemm {
    pub fn new(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k }
    }

    /// Multiply-accumulate operations.
    pub fn macs(&self) -> u64 {
        self.m as u64 * self.n as u64 * self.k as u64
    }

    /// Arithmetic operations (one MAC = 2 ops).
    pub fn ops(&self) -> u64 {
        2 * self.macs()
    }
}

/// A 2-D convolution, lowered to GEMM through im2col.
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

    #[test]
    fn gemm_counts() {
        let g = Gemm::new(4, 8, 16);
        assert_eq!(g.macs(), 512);
        assert_eq!(g.ops(), 1024);
    }
}
