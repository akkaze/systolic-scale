# systolic-scale

[English](README.md) | **简体中文**

一个脉动阵列（systolic array）加速器模拟器，后端使用
[Ramulator 2.1] 做周期精确的 DRAM 建模。
一次调用即完成仿真并直接给出性能，无需 trace 文件，也无需外部二进制。

[Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2

## 建模内容

- **阵列**：`height x width` 的 MAC 阵列，按 tile 级解析时序
  （每个输出 tile 为 `k_len + (m_len-1) + (n_len-1)` 个周期）。
- **数据流**：`ws`、`os`、`is`，以及混合 **`ws-os`**——权重固定在 PE 中、
  部分和在原地累加，非常适合 LLM **decode**（类 GEMV，`M` 小、`K`/`N` 大）。
- **片上缓冲**：按字节容量的 LRU，各数据流有不同的驻留规则。
- **片外内存**：每个未命中缓存的算子 tile 都逐请求注入 Ramulator，内存系统
  按周期推进、完成项即时回收；剩余延迟体现为 stall 周期。
- **输出**：周期数（计算/停顿/总计）、时间、DRAM 字节与请求数、SRAM 命中率、
  计算利用率、带宽利用率、GOPS。
- **兼容 `.cfg` 配置**：`--scale-config my.cfg` 可直接复用现有 INI 配置
  （`ArrayHeight`、`ArrayWidth`、`*sramszkB`、`Dataflow`、`Bandwidth` 等）。
- **Topology 文件**：`topology --file layers.csv` 仿真多层工作负载（每行一层
  GEMM），并汇总每层与整体结果。

## 架构模板

每种架构都是**参数化模板**：先选模板，再覆盖任意字段。

| preset        | 数据流 | 阵列   | SRAM   | 元素 | B/cycle | 适用场景           |
|---------------|--------|--------|--------|------|---------|--------------------|
| `scale-ws`    | ws     | 16x16  | 256KiB | 4    | 64      | 紧凑基线           |
| `scale-os`    | os     | 16x16  | 256KiB | 4    | 64      | 输出驻留           |
| `scale-is`    | is     | 16x16  | 256KiB | 4    | 64      | 输入驻留           |
| `llm-decode`  | ws-os  | 32x16  | 512KiB | 2    | 128     | 类 GEMV decode     |
| `llm-prefill` | ws     | 32x32  | 1MiB   | 2    | 256     | 大 M prefill       |

## 用法

```bash
# 查看模板
systolic-scale presets

# 一次仿真，立即得到性能
systolic-scale gemm --preset llm-decode --m 1 --n 1024 --k 1024

# 覆盖模板中的任意参数
systolic-scale gemm --preset scale-ws --height 32 --width 8 --sram-kb 512 \
    --dataflow ws-os --m 1024 --n 1024 --k 1024

# 卷积（经 im2col 转为 GEMM），JSON 输出
systolic-scale conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3 --json
```

库用法：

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

## DRAM 配置

`configs/ddr4_2400.yaml` 是完整的 Ramulator 2.1 配置（External 前端、DDR4-2400、
单通道）。其他配置可用 Ramulator Python 包生成：

```bash
python -m ramulator export my_config.py -o hbm3.yaml
```

## 文档

文档站位于 `docs/`（MkDocs Material + D2 图），发布在
<https://akkaze.github.io/systolic-scale/>。

## 模型说明

- 计算时间按 tile 解析；DRAM 时间由仿真给出。
- `ws-os` 在整个 `M` 循环中固定权重 tile，因此权重流量相比纯 `ws` 下降约
  `M` 方向 tile 数倍。
- 输出在最后一次性写回（`M*N*elem_bytes`）。

## 许可证

MIT
