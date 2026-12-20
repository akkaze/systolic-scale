//! Row-stationary (Eyeriss style): every PE row keeps its filter element and
//! broadcasts the activation, which the `os` skeleton already describes; the
//! filter is what stays resident.

use crate::config::ArrayConfig;

use super::super::operands::Operands;
use super::super::schedule::{self, Schedule};
use super::{Compute, Residency};

pub(crate) struct Rs;

impl Compute for Rs {
    fn residency(&self) -> Residency {
        Residency {
            filter: true,
            ..Residency::default()
        }
    }

    fn schedule(&self, operands: &Operands, array: &ArrayConfig) -> Schedule {
        schedule::os(operands, array.height, array.width)
    }
}
