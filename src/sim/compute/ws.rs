//! Weight-stationary: the SCALE-Sim `ws` mapping, nothing resident.

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct Ws;

impl Compute for Ws {
    fn residency(&self) -> Residency {
        Residency::default()
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::ws(operands, array.height, array.width)
    }
}
