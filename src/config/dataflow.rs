//! Array dataflow definitions.

use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Dataflow of the MAC array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dataflow {
    /// Weights stay in the array; activations stream through it.
    Ws,
    /// Partial sums stay in the array; weights/activations stream.
    Os,
    /// Activations stay in the array; weights stream.
    Is,
    /// Hybrid weight-stationary + output-stationary: weights are held in the
    /// PEs across the output-row loop, partial sums accumulate in place.
    WsOs,
    /// Hybrid activation-stationary + output-stationary: the activation tile
    /// stays in the array while weights stream through, and partial sums
    /// accumulate in place. This is the natural mapping for LLM **decode**
    /// (GEMV-like: `M` small, `K`/`N` large, weight-bandwidth bound).
    AsOs,
    /// Row-stationary (Eyeriss style): rows of both operands are kept on chip,
    /// partial sums stay in the PEs. A middle ground between `os` and `ws-os`.
    Rs,
    /// Weight + activation stationary: both operands are kept in the array.
    /// Reuse is bounded by the loop order, so this is mostly a compute-bound
    /// reference point.
    WsIs,
}

impl Dataflow {
    pub fn as_str(self) -> &'static str {
        match self {
            Dataflow::Ws => "ws",
            Dataflow::Os => "os",
            Dataflow::Is => "is",
            Dataflow::WsOs => "ws-os",
            Dataflow::AsOs => "as-os",
            Dataflow::Rs => "rs",
            Dataflow::WsIs => "ws-is",
        }
    }

    /// Whether weights are pinned in the array (loaded once per N tile).
    pub fn weights_stationary(self) -> bool {
        matches!(
            self,
            Dataflow::Ws | Dataflow::WsOs | Dataflow::WsIs | Dataflow::Rs
        )
    }

    /// Whether activations are pinned in the array across the N loop.
    pub fn activations_stationary(self) -> bool {
        matches!(self, Dataflow::Is | Dataflow::AsOs | Dataflow::WsIs)
    }

    /// Whether partial sums stay in the array across K blocks.
    pub fn output_stationary(self) -> bool {
        matches!(
            self,
            Dataflow::Os | Dataflow::WsOs | Dataflow::AsOs | Dataflow::Rs | Dataflow::WsIs
        )
    }
}

impl FromStr for Dataflow {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "ws" | "weight" | "weight-stationary" => Ok(Dataflow::Ws),
            "os" | "output" | "output-stationary" => Ok(Dataflow::Os),
            "is" | "input" | "input-stationary" => Ok(Dataflow::Is),
            "ws-os" | "wsos" | "hybrid" | "ws+os" => Ok(Dataflow::WsOs),
            "as-os" | "asos" | "as+os" | "is-os" => Ok(Dataflow::AsOs),
            "rs" | "row" | "row-stationary" => Ok(Dataflow::Rs),
            "ws-is" | "wsis" | "dual" | "dual-stationary" => Ok(Dataflow::WsIs),
            other => Err(format!(
                "unknown dataflow `{other}` (use ws|os|is|ws-os|as-os|rs|ws-is)"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hybrid_dataflow() {
        assert_eq!("ws-os".parse::<Dataflow>().unwrap(), Dataflow::WsOs);
        assert_eq!("hybrid".parse::<Dataflow>().unwrap(), Dataflow::WsOs);
        assert_eq!("WSOS".parse::<Dataflow>().unwrap(), Dataflow::WsOs);
        assert_eq!("as-os".parse::<Dataflow>().unwrap(), Dataflow::AsOs);
        assert_eq!("ASOS".parse::<Dataflow>().unwrap(), Dataflow::AsOs);
        assert_eq!(Dataflow::AsOs.as_str(), "as-os");
    }

    #[test]
    fn stationarity_flags() {
        assert!(Dataflow::WsOs.weights_stationary());
        assert!(Dataflow::WsOs.output_stationary());
        assert!(Dataflow::AsOs.activations_stationary());
        assert!(Dataflow::AsOs.output_stationary());
        assert!(!Dataflow::Ws.output_stationary());
        assert!(!Dataflow::Is.weights_stationary());
    }
}
