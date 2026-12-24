//! Dataflow: which schedule skeleton the array runs, and which operands it keeps
//! in the array instead of the on-chip buffer.
//!
//! The two choices are independent. The skeleton fixes the cycle structure of
//! the demand matrices; residency only decides whether an operand's accesses
//! bypass the scratchpad. A dataflow is therefore a pair, and the historic
//! seven names are aliases for seven of those pairs — a new mapping is a new
//! combination, not a new implementation.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Cycle structure of the array demand matrices (one per SCALE-Sim skeleton).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Skeleton {
    /// Weights stay in the array; activations stream through it.
    Ws,
    /// Partial sums stay in the array; weights and activations stream.
    Os,
    /// Activations stay in the array; weights stream.
    Is,
}

impl Skeleton {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ws => "ws",
            Self::Os => "os",
            Self::Is => "is",
        }
    }
}

impl FromStr for Skeleton {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ws" | "weight" | "weight-stationary" => Ok(Self::Ws),
            "os" | "output" | "output-stationary" => Ok(Self::Os),
            "is" | "input" | "input-stationary" => Ok(Self::Is),
            other => Err(format!(
                "unknown skeleton `{other}` (expected ws | os | is)"
            )),
        }
    }
}

/// Operands that live in the array instead of the on-chip buffer.
///
/// A resident operand is loaded once and then reused for free; everything else
/// goes through the shared scratchpad and competes for its capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Resident {
    pub ifmap: bool,
    pub filter: bool,
    pub ofmap: bool,
}

impl Resident {
    /// Nothing pinned: every operand streams through the scratchpad.
    pub const NONE: Self = Self {
        ifmap: false,
        filter: false,
        ofmap: false,
    };

    pub fn any(self) -> bool {
        self.ifmap || self.filter || self.ofmap
    }

    /// Names of the pinned operands, in operand order.
    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.ifmap {
            out.push("ifmap");
        }
        if self.filter {
            out.push("filter");
        }
        if self.ofmap {
            out.push("ofmap");
        }
        out
    }
}

/// A dataflow: one skeleton plus the operands it keeps resident.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dataflow {
    pub skeleton: Skeleton,
    pub resident: Resident,
}

impl Dataflow {
    pub const fn new(skeleton: Skeleton, resident: Resident) -> Self {
        Self { skeleton, resident }
    }

    /// Weights stay in the array; activations stream through it.
    pub const WS: Self = Self::new(Skeleton::Ws, Resident::NONE);
    /// Partial sums stay in the array; weights and activations stream.
    pub const OS: Self = Self::new(Skeleton::Os, Resident::NONE);
    /// Activations stay in the array; weights stream.
    pub const IS: Self = Self::new(
        Skeleton::Is,
        Resident {
            ifmap: true,
            filter: false,
            ofmap: false,
        },
    );
    /// Row-stationary (Eyeriss style): the `os` skeleton with the filter pinned.
    pub const RS: Self = Self::new(
        Skeleton::Os,
        Resident {
            ifmap: false,
            filter: true,
            ofmap: false,
        },
    );
    /// Weight + output stationary: weights are held in the PEs across the
    /// output-row loop and partial sums accumulate in place.
    pub const WS_OS: Self = Self::new(
        Skeleton::Ws,
        Resident {
            ifmap: false,
            filter: true,
            ofmap: false,
        },
    );
    /// Weight + activation stationary: both operands are kept in the array.
    pub const WS_IS: Self = Self::new(
        Skeleton::Ws,
        Resident {
            ifmap: true,
            filter: true,
            ofmap: false,
        },
    );
    /// Activation + output stationary: the activation tile and the partial sums
    /// stay in the array, so only weights are streamed and the output is
    /// written back once. The natural mapping for LLM **decode** (GEMV-like:
    /// `M` small, `K`/`N` large, weight-bandwidth bound).
    pub const AS_OS: Self = Self::new(
        Skeleton::Is,
        Resident {
            ifmap: true,
            filter: false,
            ofmap: true,
        },
    );

    /// Spellings accepted for the named combinations.
    const NAMED: [(&'static str, Self); 26] = [
        ("ws", Self::WS),
        ("weight", Self::WS),
        ("weight-stationary", Self::WS),
        ("os", Self::OS),
        ("output", Self::OS),
        ("output-stationary", Self::OS),
        ("is", Self::IS),
        ("input", Self::IS),
        ("input-stationary", Self::IS),
        ("rs", Self::RS),
        ("row", Self::RS),
        ("row-stationary", Self::RS),
        ("ws-os", Self::WS_OS),
        ("wsos", Self::WS_OS),
        ("hybrid", Self::WS_OS),
        ("ws+os", Self::WS_OS),
        ("ws-is", Self::WS_IS),
        ("wsis", Self::WS_IS),
        ("dual", Self::WS_IS),
        ("dual-stationary", Self::WS_IS),
        ("as-os", Self::AS_OS),
        ("asos", Self::AS_OS),
        ("as+os", Self::AS_OS),
        ("is-os", Self::AS_OS),
        ("decode", Self::AS_OS),
        ("llm-decode", Self::AS_OS),
    ];
}

impl fmt::Display for Dataflow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some((name, _)) = Self::NAMED
            .iter()
            .find(|(name, df)| df == self && !name.contains('+'))
        {
            return f.write_str(name);
        }
        f.write_str(self.skeleton.as_str())?;
        for name in self.resident.names() {
            write!(f, "+{name}")?;
        }
        Ok(())
    }
}

impl FromStr for Dataflow {
    type Err = String;

    /// Accepts a named dataflow (`ws`, `as-os`, `rs`, …) or any combination as
    /// `<skeleton>[+:]<operand>[,<operand>…]`, e.g. `is:ifmap,ofmap` or
    /// `ws+filter`. Resident operands may be spelled `ifmap|act`, `filter|weight`
    /// and `ofmap|acc`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        if let Some((_, df)) = Self::NAMED.iter().find(|(name, _)| *name == s) {
            return Ok(*df);
        }
        let mut parts = s.split([':', '+']).map(str::trim).filter(|p| !p.is_empty());
        let skeleton = parts
            .next()
            .ok_or_else(|| "empty dataflow".to_string())?
            .parse::<Skeleton>()?;
        let mut resident = Resident::NONE;
        for part in parts {
            for name in part.split(',').map(str::trim) {
                match name {
                    "" => {}
                    "ifmap" | "act" | "activation" | "i" => resident.ifmap = true,
                    "filter" | "weight" | "w" | "f" => resident.filter = true,
                    "ofmap" | "acc" | "output" | "o" => resident.ofmap = true,
                    other => {
                        return Err(format!(
                            "unknown resident operand `{other}` (expected ifmap | filter | ofmap)"
                        ))
                    }
                }
            }
        }
        Ok(Self::new(skeleton, resident))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Dataflow; 7] = [
        Dataflow::WS,
        Dataflow::OS,
        Dataflow::IS,
        Dataflow::RS,
        Dataflow::WS_OS,
        Dataflow::WS_IS,
        Dataflow::AS_OS,
    ];

    #[test]
    fn named_dataflows_round_trip() {
        for df in ALL {
            let name = df.to_string();
            assert_eq!(name.parse::<Dataflow>().unwrap(), df, "{name}");
        }
        assert_eq!(Dataflow::AS_OS.to_string(), "as-os");
        assert_eq!(Dataflow::WS_OS.to_string(), "ws-os");
    }

    #[test]
    fn aliases_map_to_the_same_pair() {
        assert_eq!("hybrid".parse::<Dataflow>().unwrap(), Dataflow::WS_OS);
        assert_eq!("WSOS".parse::<Dataflow>().unwrap(), Dataflow::WS_OS);
        assert_eq!("as+os".parse::<Dataflow>().unwrap(), Dataflow::AS_OS);
        assert_eq!("decode".parse::<Dataflow>().unwrap(), Dataflow::AS_OS);
        assert_eq!("row".parse::<Dataflow>().unwrap(), Dataflow::RS);
    }

    #[test]
    fn combinations_spell_any_pair() {
        // The two halves are independent: the same skeleton with different
        // residency is a different dataflow without any new type.
        for (text, skeleton, resident) in [
            ("os", Skeleton::Os, Resident::NONE),
            ("is", Skeleton::Is, Dataflow::IS.resident),
            (
                "is:ifmap,ofmap",
                Skeleton::Is,
                Resident {
                    ifmap: true,
                    filter: false,
                    ofmap: true,
                },
            ),
            ("is+ifmap+ofmap", Skeleton::Is, Dataflow::AS_OS.resident),
            (
                "ws+filter",
                Skeleton::Ws,
                Resident {
                    ifmap: false,
                    filter: true,
                    ofmap: false,
                },
            ),
            (
                "os:acc",
                Skeleton::Os,
                Resident {
                    ifmap: false,
                    filter: false,
                    ofmap: true,
                },
            ),
        ] {
            let df = text.parse::<Dataflow>().unwrap();
            assert_eq!(df.skeleton, skeleton, "{text}");
            assert_eq!(df.resident, resident, "{text}");
        }
        // as-os is exactly the combination, not a separate implementation.
        assert_eq!(
            "is:ifmap,ofmap".parse::<Dataflow>().unwrap(),
            Dataflow::AS_OS
        );
        assert!("bogus+ifmap".parse::<Dataflow>().is_err());
        assert!("is+bogus".parse::<Dataflow>().is_err());
        assert!("".parse::<Dataflow>().is_err());
    }

    #[test]
    fn unnamed_combinations_print_back() {
        let df: Dataflow = "is:ofmap".parse().unwrap();
        assert_eq!(df.to_string(), "is+ofmap");
        assert_eq!("is+ofmap".parse::<Dataflow>().unwrap(), df);
        assert_eq!(Dataflow::WS.to_string(), "ws");
    }
}
