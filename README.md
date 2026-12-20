# systolic-scale

**English** | [简体中文](README.zh-CN.md)

A systolic-array accelerator simulator with a **cycle-accurate
DRAM backend** powered by [Ramulator 2.1] through its *interactive* interface.
One call runs the simulation and returns performance — no external binaries
to build or wire up.

[Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2

## What it models

- **Array**: `height x width` MAC array, tile-level timing
  (`k_len + (m_len-1) + (n_len-1)` cycles per output tile).
- **Dataflows**: `ws`, `os`, `is`, and four hybrids: **`as-os`** (activations
  pinned, partial sums in place — the natural mapping for LLM **decode**),
  `ws-os` (batched decode), **`rs`** (Eyeriss-style row stationary) and
  `ws-is` (dual stationary, compute-bound reference).
- **On-chip buffer**: byte-capacity LRU, per-dataflow residency rules.
- **Off-chip memory**: every operand tile that misses the buffer is injected
  into Ramulator one request at a time; the memory system is ticked cycle by
  cycle and completions are drained as they arrive. Remaining latency appears
  as stall cycles.
- **Outputs**: cycles (compute / stall / total), time, DRAM bytes and requests,
  SRAM hit rate, compute utilization, bandwidth utilization, GOPS.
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
| `llm-prefill` | ws    | 32x32  | 1MiB  | 2    | 256     | large-M prefill     |
| `eyeriss-rs`  | rs    | 12x14  | 108KiB| 2    | 64      | row-stationary      |
| `dual-stationary` | ws-is | 16x16 | 256KiB | 2 | 128    | compute-bound bound |

## Usage

```bash
# List templates
systolic-scale presets

# Run one simulation and print performance immediately
systolic-scale gemm --preset llm-decode --m 1 --n 1024 --k 1024

# Override any template parameter
systolic-scale gemm --preset scale-ws --height 32 --width 8 --sram-kb 512 \
    --dataflow ws-os --m 1024 --n 1024 --k 1024

# Convolution (lowered to GEMM via im2col), JSON output
systolic-scale conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3 --json
```

Library:

```rust
use systolic_scale::{simulate, Gemm, SimConfig};

let mut cfg = SimConfig::default();
cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
cfg.array.height = 16;
cfg.array.width = 16;

let stats = simulate(&cfg, Gemm::new(1024, 1024, 1024))?;
println!("{}", stats);
# Ok::<(), systolic_scale::Error>(())
```

## DRAM configuration

`configs/ddr4_2400.yaml` is a full Ramulator 2.1 config (External frontend,
DDR4-2400, 1 channel). Generate others with the Ramulator Python package:

```bash
python -m ramulator export my_config.py -o hbm3.yaml
```

## Docs

The documentation site lives in `docs/` (MkDocs Material + D2 diagrams) and is
published at <https://akkaze.github.io/systolic-scale/>.

## Notes on the model

- Compute time is analytic per tile; DRAM time is simulated.
- `ws-os` pins the weight tile for the whole `M` loop, so weight traffic drops
  by a factor of the `M`-tile count versus plain `ws`.
- Outputs are written back once at the end (`M*N*elem_bytes`).

## License

MIT
