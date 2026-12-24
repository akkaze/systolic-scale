# TensorCore-Sim

[English](README.md) | **简体中文**

一个矩阵乘法加速器模拟器，覆盖脉动阵列、广播式外积和微缩放（MX）
tensor core 三族实现，后端使用 [Ramulator 2.1] 做周期精确的 DRAM 建模。
一次调用即完成仿真并直接给出性能，无需额外构建或串联外部程序。

[Ramulator 2.1]: https://github.com/CMU-SAFARI/ramulator2

## 建模内容

- **脉动阵列**：`height x width` 的 MAC 阵列，由 SCALE-Sim 风格的 **demand
  矩阵**驱动——算子按阵列尺寸折叠、按脉动流水做 skew，每一行 demand 恰好一拍。
  `ws`/`os`/`is` 三个数据流的周期数、SRAM 访问次数、映射效率与计算利用率
  与 SCALE-Sim 报告逐项一致。
- **广播式外积**（`--impl outer`）：参数化 `rows x cols` 输出驻留阵列，每拍
  直接广播一组激活和权重，无脉动波前注水/排空。`--height` / `--width` 覆盖
  默认 32×32，`--pipe-regs` 指定固定结果延迟，0 表示理想同拍结果。
- **MX tensor core**（`--impl mxcore`）：MXCore 风格的微缩放点积阵列，支持
  FP8/FP6/FP4、E8M0 块缩放和 `M/Reuse x N/NPE` 的 tile 循环（周期公式见
  [MX tensor core](docs/mxcore.md)）。
- **脉动数据流**：`ws`、`os`、`is`，以及四个混合数据流：**`as-os`**（激活与部分和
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

每种架构都是**参数化模板**：先选模板，再覆盖任意字段。下表是脉动 family；
另有 `outer-32x32` 广播外积模板和三个 `mxcore-*` 微缩放模板。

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
tensorcore presets

# 一次仿真，立即得到性能
tensorcore gemm --preset llm-decode --m 1 --n 1024 --k 1024

# MTP decode：token 数（= M）可配，省略 --m 时取模板的默认值（4）
tensorcore gemm --preset llm-mtp-decode --n 1024 --k 1024
tensorcore gemm --preset llm-mtp-decode --m 8 --n 1024 --k 1024

# 覆盖模板中的任意参数
tensorcore gemm --preset scale-ws --height 32 --width 8 --sram-kb 512 \
    --dataflow ws-os --m 1024 --n 1024 --k 1024

# 广播外积：16x64 tile，7 拍固定 MAC 延迟
tensorcore gemm --preset outer-32x32 --height 16 --width 64 --pipe-regs 7 \
    --m 128 --n 128 --k 128

# 卷积（经 im2col 转为 GEMM），JSON 输出
tensorcore conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3 --json
```

库用法：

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

## DRAM 配置

`configs/ddr4_2400.yaml` 是完整的 Ramulator 2.1 配置（External 前端、DDR4-2400、
单通道）。其他配置可用 Ramulator Python 包生成：

```bash
python -m ramulator export my_config.py -o hbm3.yaml
```

## 源码结构

每个实现 family 独占自己的目录，共享的存储与数据通路在上层：

```text
src/
  cli/            命令行子命令、参数解析与文本 / JSON 输出
  config/         实现树与内存、数据通路配置；{systolic,mx,outer} 各自的参数与模板
  sim/            各 family 的时序模型；memory/ 为所有 family 共享的存储部件
  stats/          汇总指标与 family 专属明细
  workload/       GEMM / conv / 分层负载描述
```

完整目录树与逐文件职责见英文 [README.md](README.md#source-layout)。

## 文档

文档站位于 `docs/`（MkDocs Material + D2 图），发布在
<https://akkaze.github.io/tensorcore-sim/>。

## 复现结果

结果页的曲线由一组扫描命令生成，命令清单与图的重新生成方式见英文
[README.md](README.md#reproducing-the-results) 的「Reproducing the results」一节。
`--release` 构建下周期数是确定性的。

## 模型说明

- 脉动 family 的计算时间 = demand 矩阵行数（每行一拍）；MX 与 outer 分别使用
  tile 循环和外积发射公式，DRAM 时间由仿真给出。`compute cycles` 是最终结果的
  0 基下标；脉动 family 与 SCALE-Sim 的 `Total Cycles` 同口径。
- 混合数据流的差别来自**算子驻留**：`ws` 不固定任何算子，`ws-os` 固定 filter，
  `ws-is` 两者都固定，`is` 与 `as-os` 固定激活，且 `as-os` 还让部分和留在阵列。
  被固定的行只取一次、不占片上缓冲容量，因此只有在工作集超过 SRAM 时才体现为
  DRAM 流量差异。
- 输出在最后一次性写回，大小由累加器位宽决定（`M * N * acc_bytes`），
  与激活/权重精度无关。

## 许可证

MIT
