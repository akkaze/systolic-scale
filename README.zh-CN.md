# systolic-scale

[English](README.md) | **简体中文**

一个脉动阵列（systolic array）加速器模拟器，后端使用
[Ramulator 2.1] 做周期精确的 DRAM 建模。
一次调用即完成仿真并直接给出性能，无需额外构建或串联外部程序。

[Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2

## 建模内容

- **阵列**：`height x width` 的 MAC 阵列，由 SCALE-Sim 风格的 **demand 矩阵**
  驱动——算子按阵列尺寸折叠、按脉动流水做 skew，每一行 demand 恰好一拍。
  `ws`/`os`/`is` 三个数据流的周期数、SRAM 访问次数、映射效率与计算利用率
  与 SCALE-Sim 报告逐项一致。
- **数据流**：`ws`、`os`、`is`，以及四个混合数据流：**`as-os`**（激活与部分和
  都驻留，LLM **decode** 的自然映射）、`ws-os`（连续批处理 decode）、
  **`rs`**（Eyeriss 风格行驻留）和 `ws-is`（双驻留、计算受限参考点）。
- **片上缓冲**：按字节容量的 LRU（64 B 行粒度），由未被阵列固定的算子共享。
- **片外内存**：每次缓冲未命中都注入 Ramulator，内存系统每拍推进一次、
  完成项即时回收；剩余延迟体现为 stall 周期。
- **输出**：fold 数、周期数（计算/停顿/总计）、时间、DRAM 字节与请求数、
  SRAM 访问次数与命中率、映射效率、计算利用率与整体利用率、带宽利用率、GOPS。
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
| `llm-mtp-decode` | as-os | 32x32 | 1MiB | 2   | 256     | MTP decode（默认为 4 token） |
| `llm-prefill` | ws     | 32x32  | 1MiB   | 2    | 256     | 大 M prefill       |

## 用法

```bash
# 查看模板
systolic-scale presets

# 一次仿真，立即得到性能
systolic-scale gemm --preset llm-decode --m 1 --n 1024 --k 1024

# MTP decode：token 数（= M）可配，省略 --m 时取模板的默认值（4）
systolic-scale gemm --preset llm-mtp-decode --n 1024 --k 1024
systolic-scale gemm --preset llm-mtp-decode --m 8 --n 1024 --k 1024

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

- 计算时间 = demand 矩阵行数（每行一拍）；DRAM 时间由仿真给出。
  `compute cycles` 按 SCALE-Sim 惯例报最后一行的 0 基下标（即其
  `Total Cycles`）。
- 混合数据流的差别来自**算子驻留**：`ws` 不固定任何算子，`ws-os` 固定 filter，
  `ws-is` 两者都固定，`is` 与 `as-os` 固定激活，且 `as-os` 还让部分和留在阵列。
  被固定的行只取一次、不占片上缓冲容量，因此只有在工作集超过 SRAM 时才体现为
  DRAM 流量差异。
- 输出在最后一次性写回（`M*N*elem_bytes`）。

## 许可证

MIT
