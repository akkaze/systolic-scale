//! Activation-stationary + output-stationary, the decode-oriented mapping: the
//! activation tile and the partial sums stay in the array, so only weights are
//! streamed and the output is written back once.

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct AsOs;

impl Compute for AsOs {
    fn residency(&self) -> Residency {
        Residency {
            ifmap: true,
            filter: false,
            ofmap: true,
        }
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::is(operands, array.height, array.width)
    }
}
