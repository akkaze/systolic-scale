//! Weight-stationary + input-stationary: both operands stay in the array, so a
//! layer reads each of them from DRAM exactly once.

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct WsIs;

impl Compute for WsIs {
    fn residency(&self) -> Residency {
        Residency {
            ifmap: true,
            filter: true,
            ofmap: false,
        }
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::ws(operands, array.height, array.width)
    }
}
