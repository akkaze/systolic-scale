//! Workload descriptions.

mod batch;
mod conv;
mod gemm;
mod topology;

pub use batch::BatchedGemm;
pub use conv::Conv2d;
pub use gemm::Gemm;
pub use topology::{Topology, TopologyLayer};
