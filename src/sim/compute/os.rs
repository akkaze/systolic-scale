//! Output-stationary: the SCALE-Sim `os` mapping, outputs accumulate in the
//! array (they are written back once, at the end of the layer).

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct Os;

impl Compute for Os {
    fn residency(&self) -> Residency {
        Residency::default()
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::os(operands, array.height, array.width)
    }
}
