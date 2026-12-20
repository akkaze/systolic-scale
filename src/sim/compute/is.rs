//! Input-stationary: the SCALE-Sim `is` mapping, activations stay in the array.

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct Is;

impl Compute for Is {
    fn residency(&self) -> Residency {
        Residency {
            ifmap: true,
            ..Residency::default()
        }
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::is(operands, array.height, array.width)
    }
}
