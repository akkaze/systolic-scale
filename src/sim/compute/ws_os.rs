//! Weight-stationary + output-stationary: the `ws` skeleton, but the loaded
//! weight tile stays in the array instead of being re-read for every fold.

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct WsOs;

impl Compute for WsOs {
    fn residency(&self) -> Residency {
        Residency {
            filter: true,
            ..Residency::default()
        }
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::ws(operands, array.height, array.width)
    }
}
