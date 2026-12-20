# 总览

`systolic-scale` 是一个脉动阵列加速器模拟器。阵列时序按 SCALE-Sim 的方式由
**demand 矩阵**驱动（每行一拍），片外内存由 **Ramulator 2.1** 做周期精确建模：
算子未命中片上缓存时，模拟器按拍推进内存系统，并在数据返回后继续计算。
**一次仿真调用即可得到完整性能。**

```d2
direction: right

host: 主机 / 框架 {
  style.fill: "#eef2f7"
  style.stroke: "#2dd4bf"
  style.font-color: "#1e293b"

  wl: 工作负载 {
    shape: page
    style.fill: "#1e293b"
    style.stroke: "#38bdf8"
    style.font-color: "#e2e8f0"
    gemm: GEMM (M,N,K)
    conv: Conv2D → im2col
  }
}

acc: systolic-scale {
  style.fill: "#eef2f7"
  style.stroke: "#fbbf24"
  style.font-color: "#1e293b"

  tiler: Demand 调度 {
    style.fill: "#1f2a44"
    style.stroke: "#2dd4bf"
    style.font-color: "#fbbf24"
    blk: fold / skew / bubble
  }

  array: 脉动阵列 HxW {
    shape: hexagon
    style.fill: "#ccfbf1"
    style.stroke: "#2dd4bf"
    style.font-color: "#134e4a"
  }

  sram: 片上缓冲 (LRU) {
    shape: cylinder
    style.fill: "#ffffff"
    style.stroke: "#94a3b8"
    style.font-color: "#1e293b"
  }
}

dram: Ramulator 2.1 {
  style.fill: "#f1f5f9"
  style.stroke: "#f472b6"
  style.font-color: "#9d174d"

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

## 关键特性

- **一次调用出结果**：直接在仿真循环里驱动内存系统，无外部步骤。
- **七种数据流**：`ws`、`os`、`is`，以及 `ws-os`、`as-os`（LLM decode）、
  `rs`（行驻留）、`ws-is`（双驻留）。
- **模板化架构**：每种架构是一组可覆盖的参数（阵列尺寸、SRAM、元素位宽、带宽）。
- **拓扑文件**：`topology --file layers.csv` 一次仿真多层工作负载。
- **一次出结果**：`simulate(&cfg, gemm)` 或 `systolic-scale gemm ...`。

## 快速开始

```bash
cargo build --release

# 一次仿真，立即得到性能
./target/release/systolic-scale gemm --preset llm-decode --m 1 --n 1024 --k 1024

# 查看所有架构模板
./target/release/systolic-scale presets
```

## 输出示例

```
GEMM 256x256x256  array 16x16  dataflow ws
  folds              : 256
  MACs               : 16777216
  compute cycles     : 77311
  stall cycles       : 317749
  total cycles       : 395060
  total time         : 329.085 us
  SRAM reads         : ifmap 1048576 / filter 65536 / ofmap writes 1048576
  SRAM hit / miss    : 2088960 / 73728
  DRAM read          : 4456448 B (69632 reqs)
  DRAM write         : 262144 B (4096 reqs)
  mapping efficiency : 100.0%
  compute utilization: 80.8%
  overall utilization: 16.6%
  bandwidth util.    : 18.7%
  throughput         : 102.0 GOPS
```
