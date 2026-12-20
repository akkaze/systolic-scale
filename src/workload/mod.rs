//! Workload descriptions.

mod conv;
mod gemm;
mod topology;

pub use conv::Conv2d;
pub use gemm::Gemm;
pub use topology::{Topology, TopologyLayer};
