//! Tensor layout: how a logical matrix element maps onto a cache line, a DRAM
//! channel and an SRAM logical channel (bank).
//!
//! Operands are numbered densely (`Operands::gemm`), and the simulator turns an
//! element id into an address by multiplying with the element width. Each layout
//! permutes those ids differently to model the address generator and parallel
//! datapath of a particular systolic implementation.

use crate::config::TensorLayout;

/// Physical linear index of element `id` inside a `rows x cols` row-major
/// matrix. Only `Contiguous` is unblocked; a blocked form with `tau == 1` is a
/// legal layout too (one element per group), so nothing here special-cases it.
/// Blocked forms pad their inner dimension to a multiple of `tau`.
///
/// * `ChannelBlocked`: `[c/tau, token, tau]`, with
///   `addr(r, c) = (c/tau * rows + r) * tau + c%tau`.
/// * `TokenBlocked`: `[token/tau, c, tau]`, with
///   `addr(r, c) = (r/tau * cols + c) * tau + r%tau`.
/// * `Skewed`: channel-blocked, but channel group `g` rotates the token index to
///   `(r + g) % rows`. This gives each PE column group a different phase without
///   increasing the allocation size.
pub(crate) fn permuted_id(
    layout: TensorLayout,
    rows: usize,
    cols: usize,
    id: u64,
    tau: usize,
) -> u64 {
    if matches!(layout, TensorLayout::Contiguous) || rows == 0 || cols == 0 {
        return id;
    }
    let (rows, cols, tau) = (rows as u64, cols as u64, tau.max(1) as u64);
    let (r, c) = (id / cols, id % cols);
    match layout {
        TensorLayout::Contiguous => id,
        TensorLayout::ChannelBlocked { .. } => {
            let (group, inner) = (c / tau, c % tau);
            (group * rows + r) * tau + inner
        }
        TensorLayout::TokenBlocked { .. } => {
            let (group, inner) = (r / tau, r % tau);
            (group * cols + c) * tau + inner
        }
        TensorLayout::Skewed { .. } => {
            let (group, inner) = (c / tau, c % tau);
            let skewed_r = (r + group) % rows;
            (group * rows + skewed_r) * tau + inner
        }
    }
}

/// Bytes moved by one layout-conversion pass over `bytes` of tensor data:
/// read once, write once.
pub(crate) fn conversion_bytes(bytes: u64) -> u64 {
    bytes.saturating_mul(2)
}

/// Number of column (or token) segments a blocked layout cuts an operand into.
///
/// A group is one static slice of the tensor: its elements are contiguous in
/// the address space created by [`permuted_id`], so a group is exactly the unit
/// a layout-bound datapath can hand to one controller.
pub(crate) fn group_count(layout: TensorLayout, rows: usize, cols: usize, tau: usize) -> usize {
    if rows == 0 || cols == 0 {
        return 1;
    }
    let extent = layout.group_extent(rows, cols);
    if extent == 0 {
        return 1;
    }
    extent.div_ceil(tau.max(1)).max(1)
}

/// Group (static segment) an operand element belongs to.
pub(crate) fn group_of(
    layout: TensorLayout,
    rows: usize,
    cols: usize,
    id: u64,
    tau: usize,
) -> usize {
    if rows == 0 || cols == 0 || matches!(layout, TensorLayout::Contiguous) {
        return 0;
    }
    let tau = tau.max(1);
    match layout {
        TensorLayout::Contiguous => 0,
        TensorLayout::ChannelBlocked { .. } | TensorLayout::Skewed { .. } => {
            (id as usize % cols) / tau
        }
        TensorLayout::TokenBlocked { .. } => (id as usize / cols) / tau,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_injective(layout: TensorLayout, rows: usize, cols: usize, tau: usize) {
        let ids: Vec<u64> = (0..(rows * cols) as u64)
            .map(|id| permuted_id(layout, rows, cols, id, tau))
            .collect();
        let mut seen = ids.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), rows * cols, "addresses must not collide");
        let padded = match layout {
            TensorLayout::TokenBlocked { .. } => rows.div_ceil(tau) * tau * cols,
            _ => rows * cols.div_ceil(tau) * tau,
        };
        assert!(ids.iter().all(|&a| (a as usize) < padded));
    }

    #[test]
    fn only_the_contiguous_layout_is_unblocked() {
        for id in 0..64u64 {
            assert_eq!(permuted_id(TensorLayout::Contiguous, 8, 8, id, 4), id);
        }
        // A blocked form with tau = 1 is a real layout: one element per group,
        // which is what a lane-per-element datapath asks for.
        let unit = TensorLayout::ChannelBlocked { tau: 1 };
        assert_eq!(group_count(unit, 8, 8, 1), 8);
        assert_ne!(permuted_id(unit, 8, 8, 1, 1), 1, "column-major, not serial");
        assert_injective(unit, 8, 8, 1);
    }

    #[test]
    fn channel_blocking_matches_column_vector_hardware() {
        let layout = TensorLayout::ChannelBlocked { tau: 4 };
        // (r=1, c=5) in a 4x8 matrix.
        assert_eq!(permuted_id(layout, 4, 8, 1 * 8 + 5, 4), 21);
        // Four contiguous channels of one token stay adjacent.
        let a = permuted_id(layout, 4, 8, 0, 4);
        let b = permuted_id(layout, 4, 8, 1, 4);
        assert_eq!(b - a, 1);
        // The next token is one four-element vector further along.
        let c = permuted_id(layout, 4, 8, 8, 4);
        assert_eq!(c - a, 4);
    }

    #[test]
    fn token_blocking_matches_row_vector_hardware() {
        let layout = TensorLayout::TokenBlocked { tau: 2 };
        // (r=1, c=5) -> (r/tau=0, c=5, r%tau=1).
        assert_eq!(permuted_id(layout, 4, 8, 1 * 8 + 5, 2), 11);
        // Two tokens of one channel form a contiguous vector.
        let a = permuted_id(layout, 4, 8, 5, 2);
        let b = permuted_id(layout, 4, 8, 8 + 5, 2);
        assert_eq!(b - a, 1);
        // The next channel starts after that vector.
        let next = permuted_id(layout, 4, 8, 6, 2);
        assert_eq!(next - a, 2);
    }

    #[test]
    fn skewing_rotates_each_channel_group() {
        let plain = TensorLayout::ChannelBlocked { tau: 2 };
        let skewed = TensorLayout::Skewed { tau: 2 };
        let id = 1 * 8 + 3; // r=1, channel group=1.
        assert_eq!(permuted_id(plain, 4, 8, id, 2), 11);
        assert_eq!(permuted_id(skewed, 4, 8, id, 2), 13);
    }

    #[test]
    fn blocked_layouts_are_injective_with_padding() {
        for layout in [
            TensorLayout::ChannelBlocked { tau: 3 },
            TensorLayout::TokenBlocked { tau: 3 },
            TensorLayout::Skewed { tau: 3 },
        ] {
            assert_injective(layout, 5, 7, 3);
        }
    }

    #[test]
    fn conversion_reads_and_writes() {
        assert_eq!(conversion_bytes(1024), 2048);
    }

    #[test]
    fn groups_partition_a_blocked_tensor() {
        let channel = TensorLayout::ChannelBlocked { tau: 2 };
        // 4x8 with tau = 2: four column segments of two channels each.
        assert_eq!(group_count(channel, 4, 8, 2), 4);
        assert_eq!(group_of(channel, 4, 8, 3, 2), 1);
        assert_eq!(group_of(channel, 4, 8, 3 * 8 + 7, 2), 3);
        // A group is a contiguous slice of the permuted address space: that is
        // what lets one controller own it without any exchange.
        for g in 0..4usize {
            let ids: Vec<u64> = (0..32u64)
                .filter(|&id| group_of(channel, 4, 8, id, 2) == g)
                .map(|id| permuted_id(channel, 4, 8, id, 2))
                .collect();
            assert_eq!(ids.len(), 8);
            let (lo, hi) = (*ids.iter().min().unwrap(), *ids.iter().max().unwrap());
            assert_eq!(hi - lo, 7, "group {g} must be contiguous");
        }
        let token = TensorLayout::TokenBlocked { tau: 2 };
        assert_eq!(group_count(token, 4, 8, 2), 2);
        assert_eq!(group_of(token, 4, 8, 2 * 8 + 5, 2), 1);
        // Contiguous never splits.
        assert_eq!(group_count(TensorLayout::Contiguous, 4, 8, 4), 1);
        assert_eq!(group_of(TensorLayout::Contiguous, 4, 8, 7, 4), 0);
    }
}
