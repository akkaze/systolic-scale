//! Memory and parallelism knobs that are orthogonal to the dataflows.

use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// On-chip SRAM organised as logical channels (banks).
///
/// `banks == 0` disables the bank model, which keeps the historical
/// capacity-only behaviour (and therefore the numbers published in the docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SramConfig {
    /// Number of logical channels.
    pub banks: usize,
    /// Bytes per bank word.
    pub bank_width_b: usize,
    /// Ports per bank: how many requests one bank can serve per cycle.
    pub ports: usize,
}

impl Default for SramConfig {
    fn default() -> Self {
        Self {
            banks: 0,
            bank_width_b: 16,
            ports: 1,
        }
    }
}

impl SramConfig {
    pub fn enabled(&self) -> bool {
        self.banks > 0 && self.bank_width_b > 0
    }

    /// Bytes the whole SRAM can deliver per cycle when conflict-free.
    pub fn bandwidth(&self) -> usize {
        self.banks * self.bank_width_b * self.ports.max(1)
    }
}

/// Address generation for one systolic implementation.
///
/// Layout is a hardware choice, not a graph-wide invariant. Each blocked form
/// matches a different parallel datapath; `tau == 0` derives the tile width per
/// operand so that `tau * elem_bits` fills one SRAM bank word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorLayout {
    /// Serial row-major accesses along consecutive addresses.
    Contiguous,
    /// `[c/tau, token, tau]`: feed parallel PE column groups from contiguous
    /// channel vectors.
    ChannelBlocked { tau: usize },
    /// `[token/tau, c, tau]`: feed parallel PE row groups from contiguous token
    /// vectors.
    TokenBlocked { tau: usize },
    /// Channel-blocked with a one-token phase rotation per channel group, for a
    /// skewed diagonal wavefront.
    Skewed { tau: usize },
}

impl Default for TensorLayout {
    fn default() -> Self {
        Self::Contiguous
    }
}

impl TensorLayout {
    /// Tile width for an operand of `elem_bits`, given the SRAM bank word.
    /// Explicit widths pin every operand to the same value; zero derives it per
    /// operand. `Contiguous` never tiles.
    pub fn tau_for(&self, elem_bits: u64, bank_width_b: usize) -> usize {
        match self {
            Self::Contiguous => 1,
            Self::ChannelBlocked { tau: 0 }
            | Self::TokenBlocked { tau: 0 }
            | Self::Skewed { tau: 0 } => {
                (((bank_width_b as u64 * 8) / elem_bits.max(1)) as usize).max(1)
            }
            Self::ChannelBlocked { tau } | Self::TokenBlocked { tau } | Self::Skewed { tau } => {
                (*tau).max(1)
            }
        }
    }

    /// Length of the dimension this layout slices into groups: channels for the
    /// column-blocked forms, tokens for the row-blocked form, zero (never
    /// sliced) for the contiguous layout.
    pub fn group_extent(&self, rows: usize, cols: usize) -> usize {
        match self {
            Self::Contiguous => 0,
            Self::ChannelBlocked { .. } | Self::Skewed { .. } => cols,
            Self::TokenBlocked { .. } => rows,
        }
    }

    /// Tile width that cuts one array cycle's demand into `lanes` slices.
    ///
    /// `per_cycle` is how many elements of the operand a cycle consumes, so the
    /// slices of a cycle — not the whole tensor — are what lands on the
    /// channels: a 16-lane weight operand reads 16 slices in the same cycle no
    /// matter how deep the layer is. Rounding up keeps the count at `lanes`
    /// when `lanes` does not divide `per_cycle`. `lanes <= 1` falls back to
    /// [`tau_for`].
    pub fn tau_for_lanes(
        &self,
        per_cycle: usize,
        lanes: usize,
        elem_bits: u64,
        bank_width_b: usize,
    ) -> usize {
        if lanes > 1 && per_cycle > 0 {
            per_cycle.div_ceil(lanes)
        } else {
            self.tau_for(elem_bits, bank_width_b)
        }
    }

    pub fn requires_conversion(&self) -> bool {
        !matches!(self, Self::Contiguous)
    }

    /// Layout form without its tile width.
    pub fn form(&self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::ChannelBlocked { .. } => "channel",
            Self::TokenBlocked { .. } => "token",
            Self::Skewed { .. } => "skewed",
        }
    }

    /// Configured tile width; zero means "derive it per operand".
    pub fn tau(&self) -> usize {
        match self {
            Self::Contiguous => 0,
            Self::ChannelBlocked { tau } | Self::TokenBlocked { tau } | Self::Skewed { tau } => {
                *tau
            }
        }
    }
}

impl std::fmt::Display for TensorLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contiguous => f.write_str("contiguous"),
            other => write!(f, "{}:{}", other.form(), other.tau()),
        }
    }
}

impl FromStr for TensorLayout {
    type Err = String;

    /// Accepts `contiguous`, `channel[:tau]`, `token[:tau]` and
    /// `skewed[:tau]`. A bare blocked name derives `tau` per operand.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        if matches!(
            s.as_str(),
            "contiguous" | "seq" | "serial" | "row-major" | "rowmajor"
        ) {
            return Ok(Self::Contiguous);
        }

        let (name, raw_tau) = s
            .split_once(':')
            .map_or((s.as_str(), None), |(name, tau)| (name, Some(tau)));
        let tau = match raw_tau {
            Some(raw) => {
                let tau = raw
                    .parse::<usize>()
                    .map_err(|_| format!("`{s}`: expected `{name}:<tau>`, got `{raw}`"))?;
                if tau == 0 {
                    return Err(format!("`{name}:0` is not a valid tile width"));
                }
                tau
            }
            None => 0,
        };
        match name {
            "channel" => Ok(Self::ChannelBlocked { tau }),
            "token" => Ok(Self::TokenBlocked { tau }),
            "skewed" => Ok(Self::Skewed { tau }),
            _ => Err(format!(
                "unknown layout `{s}` (expected contiguous | channel[:tau] | token[:tau] | skewed[:tau])"
            )),
        }
    }
}

/// How a transfer's cache lines are bound to the DRAM channels.
///
/// Both modes give every controller its own request stream; they differ in what
/// decides the channel of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DramBind {
    /// One contiguous span per transfer, so the channel of each line comes from
    /// the address bits (`CacheLineInterleave`): consecutive lines rotate
    /// through the controllers.
    #[default]
    Interleave,
    /// One span per layout group, each pinned to a channel by its slab. The
    /// layout decides the channel, so no address interleaving is needed and a
    /// group's traffic never leaves its controller.
    Layout,
}

impl DramBind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Interleave => "interleave",
            Self::Layout => "layout",
        }
    }

    /// `interleave_bits` that gives one slab per channel, wide enough to hold a
    /// row-level segment of `extent` cache lines in a single span.
    ///
    /// The slab is the only thing a layout binding needs from the address
    /// mapper: it is what turns "this slice lives in channel c" into plain
    /// arithmetic, so no line inside a slice can rotate to a neighbour.
    /// `Interleave` keeps whatever the DRAM config declares.
    pub fn slab_bits(&self, extent: usize) -> Option<usize> {
        match self {
            Self::Interleave => None,
            Self::Layout => Some(extent.max(1).next_power_of_two().trailing_zeros() as usize),
        }
    }
}

impl FromStr for DramBind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interleave" | "interleaved" | "bits" | "address" => Ok(Self::Interleave),
            "layout" | "static" | "slab" | "bound" => Ok(Self::Layout),
            other => Err(format!(
                "unknown DRAM binding `{other}` (expected interleave | layout)"
            )),
        }
    }
}

impl std::fmt::Display for DramBind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-operand parallel lane count: how many static slices one array cycle's
/// demand for that operand is cut into. Zero keeps the historic behaviour (the
/// slice follows the bank word).
///
/// Lanes are a property of the datapath, not of the GEMM: the same 4-lane
/// activation / 16-lane weight setting works for any problem size, and the
/// slice width is derived from the array's per-cycle demand. Slice counts do
/// not have to divide that demand or the port count; the report shows how
/// evenly the slices land on the ports.
///
/// The count is compared against the *equivalent* port count
/// ([`MemoryConfig::ports`](crate::config::MemoryConfig::ports)), never against
/// the array's columns: 16 weight lanes mean 16 parallel transfer streams, which
/// a 64-column array can just as well be fed from as a 16-column one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Lanes {
    pub act: usize,
    pub weight: usize,
    pub acc: usize,
}

impl Lanes {
    /// Same lane count for every operand.
    pub fn uniform(n: usize) -> Self {
        Self {
            act: n,
            weight: n,
            acc: n,
        }
    }
}

impl FromStr for Lanes {
    type Err = String;

    /// Accepts a bare count (`16`, every operand) or a list
    /// (`act:4,weight:16,acc:16`); omitted operands keep the derived slice.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        if s.is_empty() {
            return Err("empty lane count".to_string());
        }
        let mut lanes = Self::default();
        let mut any = false;
        for part in s.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (name, raw) = part.split_once(':').unwrap_or(("all", part));
            let n = raw
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("`{part}`: expected `<operand>:<lanes>`"))?;
            if n == 0 {
                return Err(format!("`{part}`: lane count must be at least 1"));
            }
            any = true;
            match name.trim() {
                "all" | "*" => lanes = Self::uniform(n),
                "act" | "activation" | "ifmap" => lanes.act = n,
                "weight" | "weights" | "w" | "filter" => lanes.weight = n,
                "acc" | "ofmap" | "out" | "output" => lanes.acc = n,
                other => {
                    return Err(format!(
                        "unknown operand `{other}` (expected act | weight | acc | all)"
                    ))
                }
            }
        }
        if !any {
            return Err("empty lane count".to_string());
        }
        Ok(lanes)
    }
}

/// How one operand's static slices spread over the equivalent ports.
///
/// A "port" here is one independent transfer stream, so a DRAM channel and an
/// SRAM bank × port pair are the same unit (see `MemoryConfig::ports`). The
/// spread is always measured against that count, never against the array
/// geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupBalance {
    /// Slices the operand is cut into over its whole extent.
    pub groups: usize,
    /// Slices one array cycle touches, that is the lanes actually used.
    pub per_cycle: usize,
    /// Fewest slices one port serves over the whole extent; `0` means at least
    /// one port never gets any.
    pub per_port_min: usize,
    /// Most slices one port has to serve.
    pub per_port_max: usize,
}

impl GroupBalance {
    /// `per_cycle` is the number of slices a single array cycle touches; it is
    /// the figure that matters for parallelism, while `groups` decides how the
    /// traffic spreads over time. `ports` is the equivalent port count.
    pub fn new(groups: usize, per_cycle: usize, ports: usize) -> Self {
        let ports = ports.max(1);
        Self {
            groups,
            per_cycle: per_cycle.min(groups),
            per_port_min: groups / ports,
            per_port_max: groups.div_ceil(ports),
        }
    }

    /// Every port serves the same number of slices over the whole extent.
    pub fn balanced(&self) -> bool {
        self.per_port_min == self.per_port_max
    }

    /// At least one port never gets a slice (fewer slices than ports).
    pub fn idle_ports(&self) -> bool {
        self.per_port_min == 0
    }

    /// Compact form: `1024 (16/cycle, 64/port)`.
    pub fn label(&self) -> String {
        if self.groups == 0 {
            return "0".to_string();
        }
        let spread = if self.balanced() {
            format!("{}/port", self.per_port_max)
        } else {
            format!("{}..{}/port", self.per_port_min, self.per_port_max)
        };
        format!("{} ({}/cycle, {})", self.groups, self.per_cycle, spread)
    }
}

/// How the partial sums of a split-K run are combined.
///
/// Splitting `K` gives every cluster the same output tile, so the pieces have
/// to meet somewhere. Where they meet decides the price: a tree keeps them on
/// chip and pays only the adds, DRAM pays a full round trip per copy.
///
/// The tree is a merge unit at that meeting point, not a block inside every
/// cluster: it has `fanin` input ports and `trees` copies, and the clusters
/// feed it as streams. So neither the tree count nor the adder count is tied to
/// `clusters` one-to-one — a run can have eight partials meeting at a single
/// two-input tree, and clusters that only *produce* a partial carry no adders
/// at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Reduction {
    /// Write every cluster's partial to DRAM and read it back once.
    #[default]
    Dram,
    /// Fold the partials on chip through `trees` adder trees of `fanin`
    /// inputs. Zero means "derive": one tree, fan-in two.
    Tree { trees: usize, fanin: usize },
}

impl Reduction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Dram => "dram",
            Self::Tree { .. } => "tree",
        }
    }

    /// Number of merge trees at the boundary; `None` for a DRAM reduction.
    pub fn trees(&self) -> Option<usize> {
        match self {
            Self::Dram => None,
            Self::Tree { trees, .. } => Some((*trees).max(1)),
        }
    }

    /// Inputs per tree; `None` for a DRAM reduction.
    pub fn fanin(&self) -> Option<usize> {
        match self {
            Self::Dram => None,
            Self::Tree { fanin, .. } => Some((*fanin).max(2)),
        }
    }

    /// Tree operations per output element, level by level.
    ///
    /// Level `k` has `c_k` partials to combine, of which `floor(c_k / fanin)`
    /// groups of `fanin` fit into one tree operation each; the remainder is
    /// either padded into the next level (when it alone is more than a tree can
    /// take) or combined there. `c_k / fanin` groups retire per operation, so
    /// the sum of the ladder is the number of tree operations per element —
    /// `partials - 1` for a binary tree, fewer when the trees are wider.
    pub fn ladder(&self, partials: usize) -> Vec<usize> {
        let fanin = match self.fanin() {
            Some(f) => f,
            None => return Vec::new(),
        };
        let mut ladder = Vec::new();
        let mut c = partials;
        while c > 1 {
            if c <= fanin {
                ladder.push(1);
                break;
            }
            ladder.push(c / fanin);
            c = c.div_ceil(fanin);
        }
        ladder
    }

    /// Cycles the merge takes for `partials` partial planes of `elems` outputs.
    ///
    /// A level's work is `elems * ops` tree operations spread over `trees`
    /// units, and a level cannot finish in a fraction of a cycle, so each level
    /// is rounded up on its own and the levels are then added — rounding the
    /// sum instead would understate a merge whose levels are each a little over
    /// a whole number of cycles. Levels are serial, so nothing overlaps between
    /// them. The products stay well inside `u64`: `elems` is already the plane
    /// size whose bytes the traffic side keeps in `u64`, and `ops` is at most
    /// the partial count.
    pub fn merge_cycles(&self, partials: usize, elems: u64) -> u64 {
        let trees = self.trees().unwrap_or(1) as u64;
        self.ladder(partials)
            .iter()
            .map(|ops| {
                let work = elems * *ops as u64;
                (work + trees - 1) / trees
            })
            .sum()
    }
}

impl std::fmt::Display for Reduction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dram => f.write_str("dram"),
            Self::Tree { .. } => write!(
                f,
                "tree:{}x{}",
                self.trees().unwrap_or(1),
                self.fanin().unwrap_or(2)
            ),
        }
    }
}

impl FromStr for Reduction {
    type Err = String;

    /// Accepts `dram` or `tree[:<trees>][x<fanin>]`; a bare `tree` keeps the
    /// derived plan (one tree, fan-in two).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        let (name, raw) = s
            .split_once(':')
            .map_or((s.as_str(), None), |(name, n)| (name, Some(n)));
        match name {
            "dram" | "memory" | "roundtrip" => Ok(Self::Dram),
            "tree" | "adder" | "onchip" => {
                let (trees, fanin) = match raw {
                    Some(raw) => {
                        let (trees, fanin) = raw
                            .split_once('x')
                            .map_or((raw, None), |(t, f)| (t, Some(f)));
                        let trees = trees
                            .trim()
                            .parse::<usize>()
                            .map_err(|_| format!("`{s}`: expected `tree:<trees>[x<fanin>]`"))?;
                        let fanin = fanin
                            .map(|f| f.trim().parse::<usize>())
                            .transpose()
                            .map_err(|_| format!("`{s}`: expected `tree:<trees>[x<fanin>]`"))?;
                        if fanin == Some(0) || fanin == Some(1) {
                            return Err(format!("`{s}`: an adder tree needs fan-in >= 2"));
                        }
                        (trees, fanin.unwrap_or(0))
                    }
                    None => (0, 0),
                };
                Ok(Self::Tree { trees, fanin })
            }
            other => Err(format!(
                "unknown reduction `{other}` (expected dram | tree[:<trees>[x<fanin>]])"
            )),
        }
    }
}

/// Which GEMM dimension the clusters subdivide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitAxis {
    /// Split tokens; every cluster fetches the whole weight tile.
    M,
    /// Split output columns; weights are partitioned, activations replicated.
    #[default]
    N,
    /// Split the reduction; partial sums have to be reduced afterwards.
    K,
}

impl SplitAxis {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::M => "m",
            Self::N => "n",
            Self::K => "k",
        }
    }
}

impl FromStr for SplitAxis {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" => Ok(Self::M),
            "n" => Ok(Self::N),
            "k" => Ok(Self::K),
            other => Err(format!("unknown split axis `{other}` (expected m | n | k)")),
        }
    }
}

/// Address generation of the three operands.
///
/// A layout belongs to one operand, not to the graph: the reduction axis has to
/// land contiguous inside one port band, and the three operands carry that axis
/// on different dimensions. [`Layouts::reduce_contiguous`] derives the three
/// from that single rule; [`Layouts::uniform`] pins them all to one form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layouts {
    pub ifmap: TensorLayout,
    pub filter: TensorLayout,
    pub ofmap: TensorLayout,
}

impl Default for Layouts {
    fn default() -> Self {
        Self::uniform(TensorLayout::Contiguous)
    }
}

impl Layouts {
    pub fn uniform(layout: TensorLayout) -> Self {
        Self {
            ifmap: layout,
            filter: layout,
            ofmap: layout,
        }
    }

    /// The one rule: put the reduction axis inside the port band, contiguous.
    ///
    /// * `ifmap` is `M x K`, so `K` is its column axis: a rotating activation
    ///   band is a skewed column block.
    /// * `filter` is `K x N`, so `K` is its row axis: a row block puts the
    ///   weights of one band next to each other, which is what lets a band
    ///   share one address instead of gathering.
    /// * `ofmap` is `M x N` and has no reduction axis; its accumulator band
    ///   drains along `N`, so it is column-blocked like the activations.
    pub fn reduce_contiguous(tau: usize) -> Self {
        Self {
            ifmap: TensorLayout::Skewed { tau },
            filter: TensorLayout::TokenBlocked { tau },
            ofmap: TensorLayout::ChannelBlocked { tau },
        }
    }

    /// The three layouts in operand order, `ifmap, filter, ofmap`.
    pub fn all(&self) -> [TensorLayout; 3] {
        [self.ifmap, self.filter, self.ofmap]
    }

    /// Whether any operand needs a conversion pass before the layer runs.
    pub fn any_blocked(&self) -> bool {
        self.all().iter().any(TensorLayout::requires_conversion)
    }
}

impl FromStr for Layouts {
    type Err = String;

    /// Accepts one layout for every operand (`channel:8`, `contiguous`, …) or
    /// the derived rule: `auto | reduce | reduction | rule`, which applies
    /// [`Layouts::reduce_contiguous`].
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "auto" | "reduce" | "reduction" | "rule") {
            return Ok(Self::reduce_contiguous(0));
        }
        Ok(Self::uniform(s.parse::<TensorLayout>()?))
    }
}

impl std::fmt::Display for Layouts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ifmap {} / filter {} / ofmap {}",
            self.ifmap, self.filter, self.ofmap
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_parsing() {
        assert_eq!(
            "contiguous".parse::<TensorLayout>().unwrap(),
            TensorLayout::Contiguous
        );
        assert_eq!(
            "seq".parse::<TensorLayout>().unwrap(),
            TensorLayout::Contiguous
        );
        assert_eq!(
            "channel:32".parse::<TensorLayout>().unwrap(),
            TensorLayout::ChannelBlocked { tau: 32 }
        );
        assert_eq!(
            "token".parse::<TensorLayout>().unwrap(),
            TensorLayout::TokenBlocked { tau: 0 }
        );
        assert_eq!(
            "skewed:4".parse::<TensorLayout>().unwrap(),
            TensorLayout::Skewed { tau: 4 }
        );
        assert!("channel:0".parse::<TensorLayout>().is_err());
        assert!("unified".parse::<TensorLayout>().is_err());
        assert!("banded".parse::<TensorLayout>().is_err());
    }

    #[test]
    fn tau_is_derived_per_operand_width() {
        let auto = TensorLayout::ChannelBlocked { tau: 0 };
        // 16 B bank word: fp16 -> 8, fp32 -> 4, int4 -> 32 elements per word.
        assert_eq!(auto.tau_for(16, 16), 8);
        assert_eq!(auto.tau_for(32, 16), 4);
        assert_eq!(auto.tau_for(4, 16), 32);
        // A wider bank word widens every operand's tile proportionally.
        assert_eq!(auto.tau_for(16, 64), 32);
        assert_eq!(TensorLayout::TokenBlocked { tau: 0 }.tau_for(16, 16), 8);
        // Explicit tau pins all operands, contiguous never tiles.
        assert_eq!(TensorLayout::Skewed { tau: 8 }.tau_for(4, 16), 8);
        assert_eq!(TensorLayout::Contiguous.tau_for(16, 16), 1);
        assert!(auto.requires_conversion());
        assert!(!TensorLayout::Contiguous.requires_conversion());
    }

    #[test]
    fn reduction_parsing() {
        assert_eq!("dram".parse::<Reduction>().unwrap(), Reduction::Dram);
        assert_eq!(
            "onchip".parse::<Reduction>().unwrap(),
            Reduction::Tree { trees: 0, fanin: 0 }
        );
        assert_eq!(
            "tree:4".parse::<Reduction>().unwrap(),
            Reduction::Tree { trees: 4, fanin: 0 }
        );
        assert_eq!(
            "tree:4x8".parse::<Reduction>().unwrap(),
            Reduction::Tree { trees: 4, fanin: 8 }
        );
        // A bare tree keeps the derived plan: one tree, two inputs.
        assert_eq!(
            Reduction::Tree { trees: 0, fanin: 0 }.to_string(),
            "tree:1x2"
        );
        assert_eq!(
            Reduction::Tree { trees: 4, fanin: 8 }.to_string(),
            "tree:4x8"
        );
        assert_eq!(Reduction::Dram.to_string(), "dram");
        assert!("tree:x".parse::<Reduction>().is_err());
        assert!("tree:4x1".parse::<Reduction>().is_err());
        assert!("crossbar".parse::<Reduction>().is_err());
    }

    #[test]
    fn reduction_ladder_counts_tree_operations() {
        let binary = Reduction::Tree { trees: 1, fanin: 2 };
        // Binary merge of p partials is the classic p - 1 operations.
        for p in 2..=16 {
            assert_eq!(binary.ladder(p).iter().sum::<usize>(), p - 1);
        }
        assert_eq!(binary.ladder(8), vec![4, 2, 1]);
        assert_eq!(binary.ladder(5), vec![2, 1, 1]);
        // Wider trees need fewer operations, at the cost of a wider port.
        let quad = Reduction::Tree { trees: 2, fanin: 4 };
        assert_eq!(quad.ladder(8), vec![2, 1]);
        assert_eq!(quad.ladder(4), vec![1]);
        // A tree wider than the partial count is a single operation.
        assert_eq!(quad.ladder(3), vec![1]);
        assert!(Reduction::Dram.ladder(8).is_empty());
    }

    #[test]
    fn reduction_cycles_round_once_per_level() {
        let binary = Reduction::Tree { trees: 1, fanin: 2 };
        // 8 partials, 1 element: 4 + 2 + 1 operations, one cycle each.
        assert_eq!(binary.merge_cycles(8, 1), 7);
        assert_eq!(binary.merge_cycles(8, 10), 70);
        // A wider tree does fewer, wider operations per element.
        let quad = Reduction::Tree { trees: 2, fanin: 4 };
        assert_eq!(quad.merge_cycles(8, 512), 2 * 512 / 2 + 512 / 2);
        // Rounding happens per level, not on the sum: 10/3 + 5/3 is 4 + 2 = 6
        // cycles, while rounding the total 15/3 would claim 5.
        let three = Reduction::Tree { trees: 3, fanin: 2 };
        assert_eq!(three.merge_cycles(4, 5), 6);
        // Throughput scales with the tree count, exactly.
        let wide = Reduction::Tree {
            trees: 32,
            fanin: 2,
        };
        assert_eq!(wide.merge_cycles(8, 512), 64 + 32 + 16);
        assert_eq!(Reduction::Dram.merge_cycles(8, 512), 0);
    }

    #[test]
    fn split_axis_parsing() {
        assert_eq!("n".parse::<SplitAxis>().unwrap(), SplitAxis::N);
        assert!("x".parse::<SplitAxis>().is_err());
    }

    #[test]
    fn dram_binding_parsing() {
        assert_eq!(
            "interleave".parse::<DramBind>().unwrap(),
            DramBind::Interleave
        );
        assert_eq!("layout".parse::<DramBind>().unwrap(), DramBind::Layout);
        assert_eq!("static".parse::<DramBind>().unwrap(), DramBind::Layout);
        assert!("cluster".parse::<DramBind>().is_err());
        // A layout-bound transfer needs a slab wide enough for one row segment.
        assert_eq!(DramBind::Layout.slab_bits(32), Some(5));
        assert_eq!(DramBind::Layout.slab_bits(24), Some(5));
        assert_eq!(DramBind::Interleave.slab_bits(32), None);
    }

    #[test]
    fn sram_bandwidth_counts_ports() {
        let cfg = SramConfig {
            banks: 8,
            bank_width_b: 16,
            ports: 2,
        };
        assert_eq!(cfg.bandwidth(), 256);
        assert!(!SramConfig::default().enabled());
    }

    #[test]
    fn lanes_parse_uniform_and_per_operand() {
        assert_eq!("16".parse::<Lanes>().unwrap(), Lanes::uniform(16));
        assert_eq!(
            "act:4,weight:16".parse::<Lanes>().unwrap(),
            Lanes {
                act: 4,
                weight: 16,
                acc: 0
            }
        );
        assert_eq!(
            "ifmap:4, w:16, ofmap:8".parse::<Lanes>().unwrap(),
            Lanes {
                act: 4,
                weight: 16,
                acc: 8
            }
        );
        assert!("16,act:4".parse::<Lanes>().is_ok());
        assert!("act:0".parse::<Lanes>().is_err());
        assert!("bogus:4".parse::<Lanes>().is_err());
        assert!("".parse::<Lanes>().is_err());
    }

    #[test]
    fn lanes_split_one_cycles_demand() {
        let layout = TensorLayout::ChannelBlocked { tau: 0 };
        // A 32-wide array cycle split into 16 lanes reads 2 elements per lane.
        assert_eq!(layout.tau_for_lanes(32, 16, 32, 16), 2);
        assert_eq!(layout.tau_for_lanes(32, 4, 32, 16), 8);
        // 5 lanes over 32 elements: 7 wide, still 5 slices of the cycle.
        assert_eq!(layout.tau_for_lanes(32, 5, 32, 16), 7);
        // No lane request: the historic bank-word width still decides.
        assert_eq!(layout.tau_for_lanes(32, 0, 32, 16), layout.tau_for(32, 16));
    }

    #[test]
    fn group_balance_reports_even_and_uneven_spreads() {
        let even = GroupBalance::new(1024, 16, 16);
        assert!(even.balanced());
        assert!(!even.idle_ports());
        assert_eq!(even.label(), "1024 (16/cycle, 64/port)");

        let uneven = GroupBalance::new(683, 16, 16);
        assert!(!uneven.balanced());
        assert_eq!((uneven.per_port_min, uneven.per_port_max), (42, 43));
        assert_eq!(uneven.label(), "683 (16/cycle, 42..43/port)");

        let idle = GroupBalance::new(2, 2, 16);
        assert!(idle.idle_ports());
        assert_eq!(idle.per_port_min, 0);
        // A cycle can never touch more slices than the operand has.
        assert_eq!(GroupBalance::new(2, 8, 16).per_cycle, 2);
    }
}
