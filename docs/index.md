# 总览

`systolic-scale` 是一个 SCALE-Sim 风格的脉动阵列加速器模拟器。与只做解析建模的
版本不同，它的片外内存由 **Ramulator 2.1** 逐周期驱动：算子 tile 未命中片上缓存时，
模拟器把请求逐条注入 `InteractiveMemory`，按周期推进内存系统，并在完成时立刻回收。
**一次仿真调用即可得到完整性能。**

```d2
direction: right

host: 主机 / 框架 {
  style.fill: "#0f172a"
  style.stroke: "#2dd4bf"
  style.font-color: "#e2e8f0"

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
  style.fill: "#0f172a"
  style.stroke: "#fbbf24"
  style.font-color: "#e2e8f0"

  tiler: Tile 划分 {
    style.fill: "#1f2a44"
    style.stroke: "#2dd4bf"
    style.font-color: "#fbbf24"
    blk: K 分块 / M,N tile
  }

  array: 脉动阵列 HxW {
    shape: hexagon
    style.fill: "#134e4a"
    style.stroke: "#2dd4bf"
    style.font-color: "#ccfbf1"
  }

  sram: 片上缓冲 (LRU) {
    shape: cylinder
    style.fill: "#1e293b"
    style.stroke: "#94a3b8"
    style.font-color: "#e2e8f0"
  }
}

dram: Ramulator 2.1 {
  style.fill: "#111827"
  style.stroke: "#f472b6"
  style.font-color: "#fce7f3"

  fe: External 前端
  ctrl: GenericDDR 控制器
  dev: DDR4 / DDR5 / HBM
  fe -> ctrl -> dev
}

host.wl -> acc.tiler: 形状参数
acc.tiler -> acc.array: 调度顺序
acc.tiler -> acc.sram: 命中 / 缺失
acc.sram -> dram.fe: 未命中请求 (逐条)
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

## 关键特性- **无 trace**：完全是交互式请求注入，没有 trace 文件或回放。
- **四种数据流**：`ws`、`os`、`is`，以及为 LLM decode 设计的混合 `ws-os`。
- **模板化架构**：每种架构是一组可覆盖的参数（阵列尺寸、SRAM、元素位宽、带宽）。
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
  tiles              : 256
  MACs               : 16777216
  compute cycles     : 73216
  stall cycles       : 380539
  total cycles       : 453755
  total time         : 377.978 us
  DRAM read          : 4456448 B (69632 reqs)
  DRAM write         : 262144 B (4096 reqs)
  SRAM hit / miss    : 240 / 272
  compute utilization: 14.4%
  bandwidth util.    : 16.2%
  throughput         : 88.8 GOPS
```
