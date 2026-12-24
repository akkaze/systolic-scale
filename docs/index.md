# 总览

`tensorcore-sim` 是一个矩阵乘法加速器模拟器，覆盖三族实现：SCALE-Sim 风格的
**脉动阵列**（`ws`/`os`/`is` 等 dataflow 是它的子变体）、MXCore 风格的
**微缩放（MX）tensor core**，以及无波前注水/排空的**广播式外积阵列**（见
[三种架构总览](implementations.md)）。脉动阵列的时序按 SCALE-Sim 的方式由
**demand 矩阵**驱动（每行一拍），片外内存由 **Ramulator 2.1** 做周期精确建模：
算子未命中片上缓存时，模拟器按拍推进内存系统，并在数据返回后继续计算。
**一次仿真调用即可得到完整性能。**

```d2
direction: down

host: 主机 / 框架 {
  style.fill: transparent
  style.stroke: "#2dd4bf"

  wl: 工作负载 {
    shape: page
    style.fill: "#1e293b"
    style.stroke: "#38bdf8"
    style.font-color: "#e2e8f0"
    gemm: GEMM (M,N,K)
    conv: Conv2D → im2col
  }
}

acc: tensorcore-sim {
  style.fill: transparent
  style.stroke: "#fbbf24"

  tiler: Family 调度 {
    style.fill: "#1f2a44"
    style.stroke: "#2dd4bf"
    style.font-color: "#fbbf24"
    blk: demand / tile / outer issue
  }

  array: systolic / MX / outer {
    shape: hexagon
    style.fill: transparent
    style.stroke: "#2dd4bf"
  }

  sram: 片上缓冲 (LRU) {
    shape: cylinder
    style.fill: transparent
    style.stroke: "#94a3b8"
  }
}

dram: Ramulator 2.1 {
  style.fill: transparent
  style.stroke: "#f472b6"

  fe: External 前端
  ctrl: GenericDDR 控制器
  dev: DDR4 / DDR5 / HBM
  fe -> ctrl -> dev
}

host.wl -> acc.tiler: 形状参数
acc.tiler -> acc.array: 每拍 demand
acc.tiler -> acc.sram: 命中 / 缺失
acc.sram -> dram.fe: 未命中请求
dram.dev -> acc.sram: 完成回填
acc.array -> host: Stats
```

## 阅读路径

- **模型**：三种架构并列介绍——[脉动阵列](systolic.md)、[MX tensor core](mxcore.md)、
  [广播外积](outer.md)，对比与公共记号见[三种架构总览](implementations.md)；
  每种数据流的阵列映射见[数据流与架构模板](dataflows.md)；位宽与精度契约见
  [数据通路与混合精度](datapath.md)。
- **带宽**：片上 bank / 集群 / 布局见[片上并行与张量布局](onchip-parallelism.md)，
  片外通道 / 交错粒度见[多通道并行与张量布局](memory-parallelism.md)。
- **使用**：命令与旋钮见[命令行](cli.md)，程序接口见 [Rust API](api.md)。
- **曲线**：实测性能图见[结果](results.md)，源码结构与周期记账见[设计](design.md)。

## 关键特性

- **一次调用出结果**：直接在仿真循环里驱动内存系统，无外部步骤。
- **三种实现 family**：脉动阵列、MX 微缩放核与广播式外积；后者可参数化
  `rows × cols` 和固定结果延迟，并报告广播扇出。
- **七种脉动数据流**：`ws`、`os`、`is`，以及 `ws-os`、`as-os`（LLM decode）、
  `rs`（行驻留）、`ws-is`（双驻留）。
- **混合精度数据通路**：激活 / 权重 / 累加器三者位宽独立，支持
  `fp16xint4`（fp16 激活 × int4 权重 → f32 累加器）等量化路径，时序模型按位
  计算 cache line 占用。
- **模板化架构**：每种架构是一组可覆盖的参数（阵列尺寸、SRAM、数据通路、带宽）。
- **拓扑文件**：`topology --file layers.csv` 一次仿真多层工作负载。

## 快速开始

```bash
cargo build --release

# 一次仿真，立即得到性能
./target/release/tensorcore gemm --preset llm-decode --m 1 --n 1024 --k 1024

# 查看所有架构模板
./target/release/tensorcore presets
```

## 输出示例

```
GEMM 256x256x256  systolic ws (Tin 16, Tout 16)
  folds              : 256
  MACs               : 16777216
  compute cycles     : 77311
  stall cycles       : 317749
  layout             : ifmap contiguous / filter contiguous / ofmap contiguous
  total cycles       : 395060
  total time         : 329.085 us
  SRAM reads         : ifmap 1048576 / filter 65536 / ofmap writes 1048576
  SRAM hit / miss    : 2088960 / 73728
  DRAM read          : 4456448 B (69632 reqs)
  DRAM write         : 262144 B (4096 reqs)
  DRAM channels      : 1 (interleave binding, interleave bits 0)
  channel read spread: 4456448 .. 4456448 B over 1 channels
  mapping efficiency : 100.0%
  compute utilization: 80.8%
  overall utilization: 16.6%
  bandwidth util.    : 18.7%
  throughput         : 102.0 GOPS
```

## DRAM 配置（`configs/ddr4_2400.yaml`）

```d2
dram: configs/ddr4_2400.yaml {
  shape: sql_table
  frontend: string {constraint: External}
  clock_ratio: int
  dram: string {constraint: DDR4_8Gb_x8}
  timing: string {constraint: DDR4_2400R}
  channels: int
  tck_ns: float
}
```
