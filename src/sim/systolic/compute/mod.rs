//! Per-skeleton demand scheduling.
//!
//! A dataflow is a pair: the skeleton below builds the demand matrices, and its
//! residency says which operands stay in the array. Nothing here is specific to
//! a named dataflow, so a new mapping is a new pair in the configuration rather
//! than a new module.

mod arithmetic;
mod pe;

pub use arithmetic::{
    Arithmetic, Fp16, Fp16xInt4, Fp32, Fp64, Int8xInt4, Mx, MxElem, F16, I32, I4,
};
pub use pe::{dot, gemm, Pe};

use crate::config::{ArrayConfig, Skeleton};

use super::operands::Operands;
use super::schedule::{self, Schedule};

/// Build the demand matrices of one layer with `skeleton`.
pub(crate) fn schedule_for(
    skeleton: Skeleton,
    operands: &Operands,
    array: &ArrayConfig,
) -> Schedule {
    match skeleton {
        Skeleton::Ws => schedule::ws(operands, array.height, array.width),
        Skeleton::Os => schedule::os(operands, array.height, array.width),
        Skeleton::Is => schedule::is(operands, array.height, array.width),
    }
}
