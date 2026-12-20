//! Per-dataflow demand scheduling.
//!
//! Each dataflow picks one of the three SCALE-Sim skeletons (weight, output or
//! input stationary) and declares which operands stay inside the array. The
//! skeleton fixes the cycle structure of the layer; the residency decides which
//! operand reads bypass the on-chip buffer and therefore how much DRAM traffic
//! the dataflow generates.

mod as_os;
mod is;
mod os;
mod rs;
mod ws;
mod ws_is;
mod ws_os;

use crate::config::{ArrayConfig, Dataflow};

use super::operands::Operands;
use super::schedule::Schedule;

/// Operands that live inside the array instead of the on-chip buffer.
///
/// A pinned operand is loaded from DRAM once and then reused for free;
/// everything else goes through the shared scratchpad and competes for its
/// capacity.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Residency {
    pub(crate) ifmap: bool,
    pub(crate) filter: bool,
    pub(crate) ofmap: bool,
}

/// Scheduling policy for one dataflow.
pub(crate) trait Compute: Sync {
    /// Which operands stay resident in the array.
    fn residency(&self) -> Residency;

    /// Build the demand matrices for one layer.
    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule;
}

/// Resolve the policy for a dataflow.
pub(crate) fn for_dataflow(df: Dataflow) -> &'static dyn Compute {
    match df {
        Dataflow::Ws => &ws::Ws,
        Dataflow::Os => &os::Os,
        Dataflow::Is => &is::Is,
        Dataflow::WsOs => &ws_os::WsOs,
        Dataflow::AsOs => &as_os::AsOs,
        Dataflow::Rs => &rs::Rs,
        Dataflow::WsIs => &ws_is::WsIs,
    }
}
