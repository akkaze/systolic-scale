//! Demand-matrix construction, a port of SCALE-Sim's compute model.
//!
//! Each dataflow produces three 2-D *demand matrices* (`ifmap`, `filter`,
//! `ofmap`). Rows are cycles, columns are the array's rows/columns, and `-1`
//! marks a bubble: a cycle in which that port needs no element. The three
//! matrices always have the same row count, and that count is the number of
//! compute cycles of the layer.
//!
//! The `ws`, `os` and `is` builders follow
//! `scalesim.compute.systolic_compute_{ws,os,is}` operation for operation, so
//! their cycle counts, SRAM access counts, mapping efficiency and compute
//! utilization match SCALE-Sim's reports.

use ndarray::{concatenate, s, Array2, Axis};

use super::operands::Operands;

/// A cycle in which a port needs no element.
pub(crate) const BUBBLE: i64 = -1;

/// Demand matrices plus the per-fold figures SCALE-Sim reports.
pub(crate) struct Schedule {
    /// `cycles x H` ifmap demands.
    pub(crate) ifmap: Array2<i64>,
    /// `cycles x W` filter demands.
    pub(crate) filter: Array2<i64>,
    /// `cycles x W` ofmap demands.
    pub(crate) ofmap: Array2<i64>,
    /// Ifmap elements read from SRAM (demand occurrences, bubbles excluded).
    pub(crate) ifmap_reads: u64,
    /// Filter elements read from SRAM.
    pub(crate) filter_reads: u64,
    /// Ofmap elements written to SRAM.
    pub(crate) ofmap_writes: u64,
    /// Average share of MACs that do useful work, per fold.
    pub(crate) mapping_eff: f64,
    /// Average compute utilization of the array, per fold.
    pub(crate) compute_util: f64,
    /// Number of folds (array-sized chunks of the blocked GEMM).
    pub(crate) folds: usize,
}

impl Schedule {
    /// Cycles the array needs, counting one cycle per demand row.
    pub(crate) fn rows(&self) -> usize {
        self.ifmap.nrows()
    }
}

fn div_ceil(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// A `rows x cols` block of bubbles.
fn gap(rows: usize, cols: usize) -> Array2<i64> {
    Array2::from_elem((rows, cols), BUBBLE)
}

/// Stack matrices vertically, skipping empty ones.
fn vcat(parts: Vec<Array2<i64>>) -> Array2<i64> {
    let parts: Vec<Array2<i64>> = parts.into_iter().filter(|p| p.nrows() > 0).collect();
    if parts.is_empty() {
        return gap(0, 0);
    }
    if parts.len() == 1 {
        return parts.into_iter().next().unwrap();
    }
    let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
    concatenate(Axis(0), &views).expect("demand blocks must agree on width")
}

/// `m[r0..r1, c0..c1]` as an owned matrix.
fn sub(m: &Array2<i64>, r0: usize, r1: usize, c0: usize, c1: usize) -> Array2<i64> {
    m.slice(s![r0..r1, c0..c1]).to_owned()
}

/// Pad trailing columns with bubbles.
fn pad_cols(m: Array2<i64>, width: usize) -> Array2<i64> {
    let (rows, cols) = m.dim();
    if cols >= width {
        return m;
    }
    let mut out = gap(rows, width);
    out.slice_mut(s![.., 0..cols]).assign(&m);
    out
}

/// Pad trailing rows with bubbles.
fn pad_rows(m: Array2<i64>, height: usize) -> Array2<i64> {
    let (rows, cols) = m.dim();
    if rows >= height {
        return m;
    }
    vcat(vec![m, gap(height - rows, cols)])
}

/// Reverse the row order, so the top element is pushed in last.
fn flip_rows(m: &Array2<i64>) -> Array2<i64> {
    let (rows, cols) = m.dim();
    Array2::from_shape_fn((rows, cols), |(i, j)| m[[rows - 1 - i, j]])
}

/// Slide column `c` down by `c` cycles, modelling the systolic pipeline fill.
fn skew(m: &Array2<i64>) -> Array2<i64> {
    let (rows, cols) = m.dim();
    let mut out = gap(rows + cols - 1, cols);
    for c in 0..cols {
        out.slice_mut(s![c..c + rows, c]).assign(&m.column(c));
    }
    out
}

/// Average of a list of per-fold figures.
fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// Output of one fold: the three demand blocks plus the counters SCALE-Sim
/// reports for that fold.
pub(crate) struct FoldOutput {
    pub ifmap: Array2<i64>,
    pub filter: Array2<i64>,
    pub ofmap: Array2<i64>,
    pub ifmap_reads: u64,
    pub filter_reads: u64,
    pub ofmap_writes: u64,
    pub mapping_eff: f64,
    pub compute_util: f64,
}

/// A compute skeleton: knows which dimensions the array folds along and how to
/// build the three demand blocks for a single fold.
///
/// The three skeletons (`ws`, `os`, `is`) differ only in
/// [`fold_dims`](Skeleton::fold_dims) and [`build_fold`](Skeleton::build_fold);
/// the fold loop, accumulation and final concatenation live in the generic
/// [`drive`] function, so adding a new skeleton only requires implementing
/// this trait.
pub(crate) trait Skeleton {
    /// `(row_fold_dim, col_fold_dim)` — the operand dimensions the array's
    /// rows and columns tile across.
    fn fold_dims(&self, op: &Operands) -> (usize, usize);

    /// Build the ifmap/filter/ofmap demand blocks for fold `(fr, fc)` on an
    /// `h × w` array, plus the per-fold counters.
    fn build_fold(&self, op: &Operands, fr: usize, fc: usize, h: usize, w: usize) -> FoldOutput;
}

/// Generic fold driver shared by every skeleton.
///
/// Tiles the GEMM into `row_fold × col_fold` array-sized chunks, asks the
/// skeleton for each fold's blocks, accumulates the SRAM access counters and
/// averages the per-fold efficiencies.
pub(crate) fn drive<S: Skeleton>(s: &S, op: &Operands, h: usize, w: usize) -> Schedule {
    let (sr, sc) = s.fold_dims(op);
    let row_fold = div_ceil(sr, h);
    let col_fold = div_ceil(sc, w);

    let mut ifmap = Vec::with_capacity(row_fold * col_fold);
    let mut filter = Vec::with_capacity(row_fold * col_fold);
    let mut ofmap = Vec::with_capacity(row_fold * col_fold);
    let mut ifmap_reads = 0u64;
    let mut filter_reads = 0u64;
    let mut ofmap_writes = 0u64;
    let mut mapping_eff = Vec::with_capacity(row_fold * col_fold);
    let mut compute_util = Vec::with_capacity(row_fold * col_fold);

    for fc in 0..col_fold {
        for fr in 0..row_fold {
            let out = s.build_fold(op, fr, fc, h, w);
            ifmap.push(out.ifmap);
            filter.push(out.filter);
            ofmap.push(out.ofmap);
            ifmap_reads += out.ifmap_reads;
            filter_reads += out.filter_reads;
            ofmap_writes += out.ofmap_writes;
            mapping_eff.push(out.mapping_eff);
            compute_util.push(out.compute_util);
        }
    }

    Schedule {
        ifmap: vcat(ifmap),
        filter: vcat(filter),
        ofmap: vcat(ofmap),
        ifmap_reads,
        filter_reads,
        ofmap_writes,
        mapping_eff: mean(&mapping_eff),
        compute_util: mean(&compute_util),
        folds: row_fold * col_fold,
    }
}

/// Weight-stationary skeleton: the array rows walk `K`, the columns walk `N`,
/// and all `M` rows stream through per fold.
pub(crate) struct Ws;

impl Skeleton for Ws {
    fn fold_dims(&self, op: &Operands) -> (usize, usize) {
        let (_, sr) = op.ifmap.dim();
        let sc = op.filter.ncols();
        (sr, sc)
    }

    fn build_fold(&self, op: &Operands, fr: usize, fc: usize, h: usize, w: usize) -> FoldOutput {
        let (t, sr) = op.ifmap.dim();
        let sc = op.filter.ncols();
        let k0 = fr * h;
        let k1 = (k0 + h).min(sr);
        let n0 = fc * w;
        let n1 = (n0 + w).min(sc);

        // Ifmap: the filter tile has to load first, the last column of
        // partial sums has to drain after the last row streams in.
        let ifmap_reads = (t * (k1 - k0)) as u64;
        let mut block = pad_cols(sub(&op.ifmap, 0, t, k0, k1), h);
        block = vcat(vec![gap(h, h), block, gap(w - 1, h)]);
        let ifmap = skew(&block);

        // Filter: filled in reverse so the top element enters last.
        let filter_reads = ((k1 - k0) * (n1 - n0)) as u64;
        let mut block = pad_rows(pad_cols(sub(&op.filter, k0, k1, n0, n1), w), h);
        block = flip_rows(&block);
        let sparse = block.iter().filter(|&&v| v == BUBBLE).count();
        let filter = vcat(vec![block, gap(h + w + t - 2, w)]);
        let cycles = filter.nrows() + filter.ncols() - 1;
        let mac_used = (k1 - k0).min(h) * (n1 - n0).min(w);
        let mapping_eff = (h * w - sparse) as f64 / (h * w) as f64;
        let compute_util = (mac_used * t) as f64 / (h * w * cycles) as f64;

        // Ofmap: nothing is ready until the operands have streamed in.
        let ofmap_writes = (t * (n1 - n0)) as u64;
        let block = pad_cols(sub(&op.ofmap, 0, t, n0, n1), w);
        let ofmap = skew(&vcat(vec![gap(2 * h - 1, w), block]));

        FoldOutput {
            ifmap,
            filter,
            ofmap,
            ifmap_reads,
            filter_reads,
            ofmap_writes,
            mapping_eff,
            compute_util,
        }
    }
}

pub(crate) fn ws(op: &Operands, h: usize, w: usize) -> Schedule {
    drive(&Ws, op, h, w)
}

/// Output-stationary skeleton: the rows walk `M`, the columns walk `N`, and all
/// `K` steps stream through per fold.
pub(crate) struct Os;

impl Skeleton for Os {
    fn fold_dims(&self, op: &Operands) -> (usize, usize) {
        let (sr, _) = op.ifmap.dim();
        let sc = op.filter.ncols();
        (sr, sc)
    }

    fn build_fold(&self, op: &Operands, fr: usize, fc: usize, h: usize, w: usize) -> FoldOutput {
        let (sr, t) = op.ifmap.dim();
        let sc = op.filter.ncols();
        let trans = op.ifmap.t().to_owned();
        let m0 = fr * h;
        let m1 = (m0 + h).min(sr);
        let n0 = fc * w;
        let n1 = (n0 + w).min(sc);

        // Ifmap: only the drain of the last output row is added.
        let ifmap_reads = (t * (m1 - m0)) as u64;
        let mut block = pad_cols(sub(&trans, 0, t, m0, m1), h);
        block = vcat(vec![block, gap(w - 1, h)]);
        let ifmap = skew(&block);

        // Filter: the whole K column slice streams through.
        let filter_reads = (t * (n1 - n0)) as u64;
        let block = pad_cols(sub(&op.filter, 0, t, n0, n1), w);
        let filter = skew(&vcat(vec![block, gap(h - 1, w)]));

        // Ofmap: reflected, because results drain out of the bottom edge.
        let ofmap_writes = ((m1 - m0) * (n1 - n0)) as u64;
        let mut block = pad_rows(pad_cols(sub(&op.ofmap, m0, m1, n0, n1), w), h);
        block = flip_rows(&block);
        let ofmap_writes = ofmap_writes + (block.nrows() + block.ncols()) as u64;
        let demand = vcat(vec![gap(t - 1, w), block]);
        let cycles = demand.nrows() + demand.ncols() - 1;
        let mac_used = (m1 - m0).min(h) * (n1 - n0).min(w);
        let mapping_eff = mac_used as f64 / (h * w) as f64;
        let compute_util = (mac_used * t) as f64 / (h * w * cycles) as f64;
        let ofmap = skew(&demand);

        FoldOutput {
            ifmap,
            filter,
            ofmap,
            ifmap_reads,
            filter_reads,
            ofmap_writes,
            mapping_eff,
            compute_util,
        }
    }
}

pub(crate) fn os(op: &Operands, h: usize, w: usize) -> Schedule {
    drive(&Os, op, h, w)
}

/// Input-stationary skeleton: the rows walk `K`, the columns walk `M`, and all
/// `N` filters stream through per fold.
pub(crate) struct Is;

impl Skeleton for Is {
    fn fold_dims(&self, op: &Operands) -> (usize, usize) {
        let (_, sr) = op.ifmap.dim();
        let sc = op.ifmap.nrows();
        (sr, sc)
    }

    fn build_fold(&self, op: &Operands, fr: usize, fc: usize, h: usize, w: usize) -> FoldOutput {
        let (sc, sr) = op.ifmap.dim();
        let t = op.filter.ncols();
        let trans = op.ifmap.t().to_owned();
        let k0 = fr * h;
        let k1 = (k0 + h).min(sr);
        let m0 = fc * w;
        let m1 = (m0 + w).min(sc);

        // Ifmap: the stationary operand, filled in reverse order.
        let ifmap_reads = ((k1 - k0) * (m1 - m0)) as u64;
        let mut block = pad_rows(pad_cols(sub(&trans, k0, k1, m0, m1), w), h);
        block = flip_rows(&block);
        let ifmap = vcat(vec![block, gap(h + w + t - 2, w)]);
        let cycles = ifmap.nrows() + ifmap.ncols() - 1;
        let mac_used = (k1 - k0).min(h) * (m1 - m0).min(w);
        let mapping_eff = mac_used as f64 / (h * w) as f64;
        let compute_util = (mac_used * t) as f64 / (h * w * cycles) as f64;

        // Filter: loaded first, drained last, then skewed.
        let filter_reads = ((k1 - k0) * t) as u64;
        let block = pad_cols(sub(&op.filter, k0, k1, 0, t).t().to_owned(), h);
        let filter = skew(&vcat(vec![gap(h, h), block, gap(w - 1, h)]));

        // Ofmap: transposed back so each column drains one filter result.
        let ofmap_writes = ((m1 - m0) * t) as u64;
        let block = pad_cols(sub(&op.ofmap, m0, m1, 0, t).t().to_owned(), w);
        let ofmap = skew(&vcat(vec![gap(2 * h - 1, w), block]));

        FoldOutput {
            ifmap,
            filter,
            ofmap,
            ifmap_reads,
            filter_reads,
            ofmap_writes,
            mapping_eff,
            compute_util,
        }
    }
}

pub(crate) fn is(op: &Operands, h: usize, w: usize) -> Schedule {
    drive(&Is, op, h, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows, `(ifmap, filter, ofmap)` SRAM access counts, mapping efficiency
    /// and compute utilization, taken verbatim from SCALE-Sim runs of the same
    /// GEMM on the same array. Rows and accesses differ per dataflow, so each
    /// case carries one entry per skeleton (`ws`, `os`, `is`).
    struct Reference {
        m: usize,
        n: usize,
        k: usize,
        h: usize,
        w: usize,
        rows: [usize; 3],
        reads: [(u64, u64, u64); 3],
        mapping_eff: [f64; 3],
        compute_util: [f64; 3],
    }

    const REFERENCES: &[Reference] = &[
        Reference {
            m: 16,
            n: 16,
            k: 16,
            h: 4,
            w: 4,
            rows: [416, 352, 416],
            reads: [(1024, 256, 1024), (1024, 1024, 384), (256, 1024, 1024)],
            mapping_eff: [1.0, 1.0, 1.0],
            compute_util: [
                0.551_724_137_931_034_5,
                0.727_272_727_272_727_3,
                0.551_724_137_931_034_5,
            ],
        },
        Reference {
            m: 8,
            n: 12,
            k: 16,
            h: 4,
            w: 4,
            rows: [216, 132, 176],
            reads: [(384, 192, 384), (384, 384, 144), (128, 384, 384)],
            mapping_eff: [1.0, 1.0, 1.0],
            compute_util: [0.380_952_380_952_380_9, 0.727_272_727_272_727_3, 0.48],
        },
        Reference {
            m: 7,
            n: 5,
            k: 9,
            h: 4,
            w: 4,
            rows: [102, 60, 90],
            reads: [(126, 45, 105), (126, 90, 67), (63, 90, 105)],
            mapping_eff: [0.468_75, 0.546_875, 0.656_25],
            compute_util: [0.164_062_5, 0.328_125, 0.182_291_666_666_666_66],
        },
        Reference {
            m: 16,
            n: 16,
            k: 16,
            h: 8,
            w: 8,
            rows: [152, 120, 152],
            reads: [(512, 256, 512), (512, 512, 320), (256, 512, 512)],
            mapping_eff: [1.0, 1.0, 1.0],
            compute_util: [
                0.355_555_555_555_555_5,
                0.533_333_333_333_333_3,
                0.355_555_555_555_555_5,
            ],
        },
    ];

    fn check(build: fn(&Operands, usize, usize) -> Schedule, which: usize, df: &str) {
        for r in REFERENCES {
            let s = build(&Operands::gemm(r.m, r.n, r.k), r.h, r.w);
            let tag = format!("{df} {}x{}x{} on {}x{}", r.m, r.n, r.k, r.h, r.w);
            let rows = r.rows[which];
            assert_eq!(s.rows(), rows, "{tag}: cycles");
            assert_eq!(s.ifmap.ncols(), r.h, "{tag}: ifmap width");
            assert_eq!(s.filter.ncols(), r.w, "{tag}: filter width");
            assert_eq!(s.ofmap.ncols(), r.w, "{tag}: ofmap width");
            assert_eq!(s.filter.nrows(), rows, "{tag}: filter rows");
            assert_eq!(s.ofmap.nrows(), rows, "{tag}: ofmap rows");
            let reads = (s.ifmap_reads, s.filter_reads, s.ofmap_writes);
            assert_eq!(reads, r.reads[which], "{tag}: SRAM accesses");
            let mapping_eff = r.mapping_eff[which];
            assert!(
                (s.mapping_eff - mapping_eff).abs() < 1e-12,
                "{tag}: mapping efficiency {} != {mapping_eff}",
                s.mapping_eff
            );
            let compute_util = r.compute_util[which];
            assert!(
                (s.compute_util - compute_util).abs() < 1e-12,
                "{tag}: compute utilization {} != {compute_util}",
                s.compute_util
            );
        }
    }

    #[test]
    fn ws_matches_scale_sim() {
        check(ws, 0, "ws");
    }

    #[test]
    fn os_matches_scale_sim() {
        check(os, 1, "os");
    }

    #[test]
    fn is_matches_scale_sim() {
        check(is, 2, "is");
    }
}
