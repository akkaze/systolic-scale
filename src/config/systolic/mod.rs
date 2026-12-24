//! Systolic-array family: array geometry, dataflow and SCALE-Sim templates.
//!
//! Everything specific to a systolic array lives here: the demand-matrix
//! skeleton ([`dataflow`]), the geometry ([`ArrayConfig`]), the SCALE-Sim
//! template table ([`presets`]) and the `.cfg` (INI) reader ([`scale_ini`]).
//! The memory hierarchy, datapath and the top-level [`SimConfig`] are shared
//! with the other families and stay in the parent module.
//!
//! [`SimConfig`]: crate::config::SimConfig

pub mod dataflow;
pub mod presets;
pub mod scale_ini;

pub use dataflow::{Dataflow, Resident, Skeleton};
pub use presets::{ArchPreset, PRESETS};
pub use scale_ini::ScaleIni;

use super::SplitAxis;

/// Geometry of the systolic array.
#[derive(Debug, Clone)]
pub struct ArrayConfig {
    /// Rows of MACs.
    pub height: usize,
    /// Columns of MACs.
    pub width: usize,
    pub dataflow: Dataflow,
    /// Number of independent clusters running in lockstep.
    pub clusters: usize,
    /// Which GEMM dimension the clusters subdivide.
    pub split: SplitAxis,
}

impl Default for ArrayConfig {
    fn default() -> Self {
        Self {
            height: 16,
            width: 16,
            dataflow: Dataflow::WS,
            clusters: 1,
            split: SplitAxis::N,
        }
    }
}

impl ArrayConfig {
    /// Aggregate MAC slots per cycle across all clusters.
    pub fn peak_macs_per_cycle(&self) -> usize {
        self.height * self.width * self.clusters.max(1)
    }

    /// `Tin`: inputs entering the array per cycle, that is the depth one cycle
    /// reduces along the reduction axis.
    ///
    /// A systolic array with `Tin x Tout` ports eats `Tin` activations and
    /// `Tout` weights per cycle. The demand matrices say exactly that: the
    /// `ifmap` row is `height` wide, the `filter` and `ofmap` rows are `width`
    /// wide. The reduction axis is therefore sharded into `ceil(K / Tin)`
    /// serial pieces, which is the array's fold count.
    pub fn tin(&self) -> usize {
        self.height
    }

    /// `Tout`: weights entering and partial sums leaving the array per cycle.
    ///
    /// This is the width of the `filter` and `ofmap` demand rows, so it bounds
    /// both the weight lanes and the accumulator lanes.
    pub fn tout(&self) -> usize {
        self.width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tin_and_tout_follow_the_array() {
        // Tin is the per-cycle input width, Tout the per-cycle weight/output
        // width; both are just the array's two dimensions under their usual
        // systolic names.
        let array = ArrayConfig {
            height: 256,
            width: 64,
            ..ArrayConfig::default()
        };
        assert_eq!(array.tin(), 256);
        assert_eq!(array.tout(), 64);
        assert_eq!(array.peak_macs_per_cycle(), 256 * 64);
    }
}
