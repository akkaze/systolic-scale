# TensorCore-Sim

**English** | [简体中文](README.zh-CN.md)

A matrix-multiplication accelerator simulator with a **cycle-accurate
DRAM backend** powered by [Ramulator 2.1] through its *interactive* interface.
The accelerator is described by an implementation tree: a **family** (systolic
array, microscaling tensor core) and, inside it, the concrete variant
(dataflow, array shape, MX parameters). One call runs the simulation and returns
performance — no external binaries to build or wire up.

[Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2

## What it models

The accelerator is a two-level tree: a **family** and, inside it, the family's
own variant. `as`/`ws`/`os` are dataflows of the systolic family, not siblings
of another engine.

- **Systolic array** (`--impl systolic`, the default): `height x width` MAC
  array driven by SCALE-Sim style **demand matrices** — operands are folded into
  array-sized chunks, skewed for the systolic pipeline, and every demand row
  costs exactly one cycle. For `ws`, `os` and `is` the cycle counts, SRAM access
  counts, mapping efficiency and compute utilization match SCALE-Sim's reports
  bit for bit.
- **Broadcast outer product** (`--impl outer`): a parameterised `rows x cols`
  output-stationary array. Each cycle broadcasts one activation and one weight
  vector directly to every PE, with no systolic wavefront fill/drain. With the
  32x32 default one activation value feeds the 32 MACs of its row and one
  weight feeds the 32 MACs of its column in the same cycle: row/column spatial
  reuse, not reuse carried across cycles.
  `--height` / `--width` override the default 32x32 tile and `--pipe-regs`
  selects the fixed result latency (zero for an ideal same-cycle result).
- **MX tensor core** (`--impl mxcore`): MXCore's microscaling dot-product array
  — `vector_size x npe` lanes over `E5M2`/`E4M3`/`FP6`/`FP4` operands with one
  `E8M0` scale per 32-element block, FP32 accumulation, an optional FP32→MX
  output quantizer, and the `M/Reuse x N/NPE` tile loop with its `IterCount`
  register. See [docs/implementations.md](docs/implementations.md) for the
  cycle formulas of all three families.
- **Dataflows**: `ws`, `os`, `is`, and four hybrids: **`as-os`** (activations
  and partial sums pinned — the natural mapping for LLM **decode**),
  `ws-os` (batched decode), **`rs`** (Eyeriss-style row stationary) and
  `ws-is` (dual stationary, compute-bound reference).
- **On-chip buffer**: byte-capacity LRU over 64 B lines, shared by the operands
  a dataflow does not pin.
- **Off-chip memory**: every buffer miss is injected into Ramulator; the memory
  system is ticked once per array cycle and completions are drained as they
  arrive. Remaining latency appears as stall cycles.
- **Outputs**: folds, cycles (compute / stall / total), time, DRAM bytes and
  requests, SRAM accesses and hit rate, mapping efficiency, compute and overall
  utilization, bandwidth utilization, GOPS.
- **`.cfg` compatible**: `--scale-config my.cfg` reuses an existing INI
  configuration (`ArrayHeight`, `ArrayWidth`, `*sramszkB`, `Dataflow`,
  `Bandwidth`, …).
- **Topology files**: `topology --file layers.csv` simulates a multi-layer
  workload (one GEMM per row) and aggregates per-layer results.

## Architecture templates

Architectures are **parameterised templates** — pick one, then override any
field:

| preset        | flow  | array  | SRAM  | elem | B/cycle | intended use        |
|---------------|-------|--------|-------|------|---------|---------------------|
| `scale-ws`    | ws    | 16x16  | 256KiB| 4    | 64      | compact baseline    |
| `scale-os`    | os    | 16x16  | 256KiB| 4    | 64      | output stationary   |
| `scale-is`    | is    | 16x16  | 256KiB| 4    | 64      | input stationary    |
| `llm-decode`  | as-os | 32x16  | 512KiB| 2    | 128     | GEMV-like decode    |
| `llm-mtp-decode` | as-os | 32x32 | 1MiB | 2   | 256     | MTP decode (4 tokens) |
| `llm-prefill` | ws    | 32x32  | 1MiB  | 2    | 256     | large-M prefill     |
| `eyeriss-rs`  | rs    | 12x14  | 108KiB| 2    | 64      | row-stationary      |
| `dual-stationary` | ws-is | 16x16 | 256KiB | 2 | 128    | compute-bound bound |

Other families have their own templates: `outer-32x32` (broadcast outer
product) and `mxcore-32x32` / `mxcore-16x64` / `mxcore-8x128` (microscaling).
Every shape remains overridable; 32 is a default, not a hard-coded constant.

## Usage

```bash
# List templates
tensorcore presets

# Run one simulation and print performance immediately
tensorcore gemm --preset llm-decode --m 1 --n 1024 --k 1024

# MTP decode: the token count is `--m`, defaulting to the template's 4
tensorcore gemm --preset llm-mtp-decode --n 1024 --k 1024
tensorcore gemm --preset llm-mtp-decode --m 8 --n 1024 --k 1024

# Override any template parameter
tensorcore gemm --preset scale-ws --height 32 --width 8 --sram-kb 512 \
    --dataflow ws-os --m 1024 --n 1024 --k 1024

# Parameterised broadcast outer product: 16x64 tile, seven-cycle MAC latency
tensorcore gemm --preset outer-32x32 --height 16 --width 64 --pipe-regs 7 \
    --m 128 --n 128 --k 128

# Convolution (lowered to GEMM via im2col), JSON output
tensorcore conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3 --json
```

Library:

```rust
use tensorcore_sim::{simulate, Gemm, Implementation, SimConfig};

let mut cfg = SimConfig::default();
cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
if let Implementation::Systolic(array) = &mut cfg.implementation {
    array.height = 16;
    array.width = 16;
}

let stats = simulate(&cfg, Gemm::new(1024, 1024, 1024))?;
println!("{}", stats);
# Ok::<(), tensorcore_sim::Error>(())
```

## DRAM configuration

`configs/ddr4_2400.yaml` is a full Ramulator 2.1 config (External frontend,
DDR4-2400, 1 channel). Generate others with the Ramulator Python package:

```bash
python -m ramulator export my_config.py -o hbm3.yaml
```

## Source layout

Each implementation family owns its directories; the shared storage parts and
datapath sit above them. `config/{systolic,mx,outer}` hold only that family's
parameters and templates, `sim/{systolic,mx,outer}` only its timing model, and
`stats/` keeps the family-specific detail (`mx.rs`, `outer.rs`) apart as well.

```text
src/
  lib.rs            one-shot simulate() entry point and public re-exports
  main.rs           thin binary shell -> cli::run()
  cli/
    mod.rs          sub-command dispatch
    args.rs         clap flags and config resolution (templates / SCALE cfg / overrides)
    report.rs       text and JSON output
  config/
    mod.rs          Implementation tree / MemoryConfig / SimConfig (shared)
    datapath.rs     PE datapath: activation / weight / accumulator element types
    memory.rs       SramConfig, TensorLayout, SplitAxis
    systolic/       systolic family
      mod.rs        ArrayConfig (geometry + dataflow + clusters)
      dataflow.rs   dataflow enum and parsing
      presets.rs    parameterised architecture templates
      scale_ini.rs  .cfg (INI) compatibility reader
    mx/             MX tensor-core family
      mod.rs        MxConfig / MxFormat (MX element formats, E8M0 scaling)
      presets.rs    MXCore templates
    outer/          broadcast outer-product family
      mod.rs        OuterProductConfig (tile geometry + fixed MAC latency)
      presets.rs    outer-product templates
  sim/
    mod.rs          per-family dispatch run(), Error, public exports
    systolic/
      mod.rs        Simulator export
      engine.rs     row-by-row demand driving and cycle accounting
      cluster.rs    multi-cluster split (M / N / K) and replication
      operands.rs   operand matrices (ndarray, element id is the address)
      schedule.rs   demand-matrix skeletons (ws / os / is) and fold stats
      compute/
        arithmetic.rs  Arithmetic trait (mixed-precision MAC) and F16/I4
        pe.rs          Pe<Arithmetic> plus gemm/dot functional compute
    mx/mod.rs       MXCore tile loop (analytic)
    outer/mod.rs    broadcast outer product: issue slots + fixed MAC latency
    memory/         storage parts (shared by all families)
      dram.rs         Ramulator driver (per-channel bytes from addresses)
      dram_config.rs  channel count / interleave granularity YAML rewrite
      layout.rs       element id -> address: contiguous or channelled
      sram/           on-chip buffer: capacity, LRU, per-cycle bank conflicts
      read_buffer.rs  read request accounting
      write_buffer.rs write request accounting
  stats/
    mod.rs          aggregated Stats and derived metrics
    mx.rs           MX detail (tile loop, beats, operand bytes)
    outer.rs        outer-product detail (issue slots, fan-out, bus widths)
  workload/
    gemm.rs / conv.rs  workload descriptions
```

## Reproducing the results

The charts on the [results page](https://akkaze.github.io/tensorcore-sim/results/)
come from these sweeps. Build with `--release`: results are deterministic, a
debug build only changes the wall-clock time, not the cycle counts.

```bash
cargo build --release

# Small GEMM: problem size sweep (16x16, fp32, 256 KiB, 64 B/cycle)
for s in 64 96 128 160 192 224 256 320 384; do
  ./target/release/tensorcore gemm --m $s --n $s --k $s --json
done

# Decode: batch size x dataflow (32x16, fp16, 512 KiB, 128 B/cycle, N = K = 2048)
for m in 1 2 4 8 16 32 64 128; do
  for df in ws os is as-os; do
    ./target/release/tensorcore gemm \
      --height 32 --width 16 --datapath fp16 --sram-kb 512 \
      --bytes-per-cycle 128 --dataflow $df --m $m --n 2048 --k 2048 --json
  done
done

# Seven dataflows, working set far beyond SRAM (128x128x128, 4x4, 16 KiB)
for df in ws os is ws-os ws-is as-os rs; do
  ./target/release/tensorcore gemm \
    --height 4 --width 4 --sram-kb 16 \
    --dataflow $df --m 128 --n 128 --k 128 --json
done

# MTP decode scan (N = K = 128, 16x16, fp16, 16 KiB)
for m in 1 2 4 8 16; do
  for df in ws os is ws-os ws-is as-os rs; do
    ./target/release/tensorcore gemm \
      --height 16 --width 16 --datapath fp16 --sram-kb 16 \
      --dataflow $df --m $m --n 128 --k 128 --json
  done
done

# Mixed precision datapaths (64x64x64, ws, 16 KiB)
for dp in fp32 fp16 fp16xint4; do
  ./target/release/tensorcore gemm \
    --height 16 --width 16 --sram-kb 16 --dataflow ws \
    --datapath $dp --m 64 --n 64 --k 64 --json
done
```

The figure sources are `docs/figures/*.typ` (Typst + CeTZ); each chart is
rendered twice so the site can swap it with the color scheme:

```bash
for f in gemm-scale decode-batch dataflow-bars mtp-sweep precision-bars \
         arch-diff arch-cycles arch-throughput arch-smallk; do
  typst compile docs/figures/$f.typ docs/assets/$f.svg -f svg
  typst compile --input dark=1 docs/figures/$f.typ docs/assets/$f-dark.svg -f svg
done

# The difference matrix on the overview page also ships a stacked layout that
# replaces the three-column one on phones (see docs/stylesheets/extra.css).
typst compile --input narrow=1 docs/figures/arch-diff.typ docs/assets/arch-diff-narrow.svg -f svg
typst compile --input narrow=1 --input dark=1 docs/figures/arch-diff.typ docs/assets/arch-diff-narrow-dark.svg -f svg
```

The cross-architecture comparison on the overview page uses the same conditions
for all three families (256 MAC/cycle, 512 KiB SRAM, 128 B/cycle):

```bash
common="--sram-kb 512 --bytes-per-cycle 128"
for s in 256 1024; do
  ./target/release/tensorcore gemm --height 16 --width 16 --datapath fp16 \
    --dataflow ws $common --m $s --n $s --k $s
  ./target/release/tensorcore gemm --height 16 --width 16 --datapath fp16 \
    --dataflow ws-is $common --m $s --n $s --k $s
  ./target/release/tensorcore gemm --impl outer --height 16 --width 16 \
    --datapath fp16 --pipe-regs 0 $common --m $s --n $s --k $s
  ./target/release/tensorcore gemm --impl mxcore --vector-size 32 --npe 8 \
    --mx-format fp8 $common --m $s --n $s --k $s
done

# GEMV-shaped decode, where the ordering changes
./target/release/tensorcore gemm --height 16 --width 16 --datapath fp16 \
  --dataflow os $common --m 1 --n 2048 --k 2048
./target/release/tensorcore gemm --impl outer --height 16 --width 16 \
  --datapath fp16 --pipe-regs 0 $common --m 1 --n 2048 --k 2048
./target/release/tensorcore gemm --impl mxcore --vector-size 32 --npe 8 \
  --mx-format fp8 $common --m 1 --n 2048 --k 2048

# Small-K startup cost: same array, only the reduction depth changes
for k in 1 4 16 64 256; do
  ./target/release/tensorcore gemm --height 16 --width 16 --datapath fp16 \
    --dataflow ws $common --m 256 --n 256 --k $k
  ./target/release/tensorcore gemm --impl outer --height 16 --width 16 \
    --datapath fp16 --pipe-regs 0 $common --m 256 --n 256 --k $k
  ./target/release/tensorcore gemm --impl mxcore --vector-size 32 --npe 8 \
    --mx-format fp8 $common --m 256 --n 256 --k $k
done

# The wide MX variant quoted in the text (1024 MAC/cycle, fp4)
./target/release/tensorcore gemm --impl mxcore --vector-size 32 --npe 32 \
  --mx-format fp4 $common --m 1024 --n 1024 --k 1024
```

## Docs

The documentation site lives in `docs/` (MkDocs Material + D2 diagrams) and is
published at <https://akkaze.github.io/tensorcore-sim/>.

## Notes on the model

- For a systolic run, compute time is one cycle per demand-matrix row; for MX
  and outer-product runs it comes from their tile / issue formulas. DRAM time
  is simulated. `compute cycles` is the 0-based index of the final result,
  matching SCALE-Sim's `Total Cycles` convention for systolic runs.
- Operand residency is what separates the hybrid dataflows: `ws` keeps nothing
  pinned, `ws-os` pins the filter, `ws-is` pins both operands, `is` and `as-os`
  pin the activations, and `as-os` additionally keeps the partial sums in the
  array. Pinned lines are fetched once and bypass the on-chip buffer, so they
  only change DRAM traffic once the working set outgrows the SRAM.
- Outputs are written back once at the end, sized by the accumulator width
  (`M * N * acc_bytes`), independent of activation/weight precision.

## License

MIT
