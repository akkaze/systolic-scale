# Rust API

```rust
use systolic_scale::{
    simulate, ArchPreset, Dataflow, Gemm, Conv2d, SimConfig, Simulator, Stats, PRESETS,
};
```

## 一次调用

```rust
let stats = simulate(&cfg, Gemm::new(1024, 1024, 1024))?;
println!("{stats}");
```

`simulate` 内部构造 `Simulator`、跑完一次交互式仿真并返回 [`Stats`]。

## 分步控制

```rust
let mut sim = Simulator::new(cfg, gemm)?;
// ... 可在此做其他准备工作
let stats: Stats = sim.run()?;
```

## 配置

```rust
use systolic_scale::{Dataflow, SimConfig};

let mut cfg = SimConfig::default();
cfg.array.height = 32;
cfg.array.width = 16;
cfg.array.dataflow = Dataflow::WsOs;   // 或 "ws-os".parse()?
cfg.memory.sram_kb = 512;
cfg.memory.elem_bytes = 2;             // fp16
cfg.memory.bytes_per_cycle = 128.0;
cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
cfg.double_buffer = true;
```

## 架构模板

```rust
use systolic_scale::ArchPreset;

let t = ArchPreset::get("llm-decode").unwrap();
let mut cfg = t.to_config("configs/ddr4_2400.yaml");

// 模板只是默认值，任意字段都可以覆盖
cfg.array.width = 32;
cfg.memory.sram_kb = 1024;
```

## 卷积

```rust
use systolic_scale::Conv2d;

let conv = Conv2d {
    h: 56, w: 56, c: 64, k: 64,
    r: 3, s: 3, stride: 1, padding: 0,
};
let gemm = conv.to_gemm();   // im2col 展开
let stats = simulate(&cfg, gemm)?;
```

## 类型关系（UML + 端口）

```d2
SimConfig: {
  shape: class
  +array: ArrayConfig
  +memory: MemoryConfig
  +double_buffer: bool
}

Simulator: {
  shape: class
  -cfg: SimConfig
  -policy: Compute
  -dram: Dram
  -scratchpad: Scratchpad
  +run(): Stats
}

Stats: {
  shape: class
  +total_cycles: u64
  +compute_utilization: f64
  +bandwidth_utilization: f64
}

SimConfig.array -> Simulator.cfg: 几何/数据流
SimConfig.memory -> Simulator.dram: DRAM 配置
Simulator.run -> Stats: 返回
```

## 统计

```rust
pub struct Stats {
    pub m: usize, pub n: usize, pub k: usize,
    pub array_height: usize, pub array_width: usize,
    pub dataflow: String,
    pub folds: u64, pub macs: u64, pub ops: u64,
    pub compute_cycles: u64, pub stall_cycles: u64, pub total_cycles: u64,
    pub total_time_ns: f64,
    pub dram_read_bytes: u64, pub dram_write_bytes: u64,
    pub dram_read_requests: u64, pub dram_write_requests: u64,
    pub sram_ifmap_reads: u64, pub sram_filter_reads: u64, pub sram_ofmap_writes: u64,
    pub sram_hits: u64, pub sram_misses: u64,
    pub mapping_efficiency: f64,
    pub compute_utilization: f64,
    pub overall_utilization: f64,
    pub bandwidth_utilization: f64,
    pub achieved_gops: f64,
}
```

`Stats` 实现了 `Display`（人读）与 `Serialize`（JSON）。派生指标在
`finalize` 中由原始计数器计算：

- `total_cycles = compute_cycles + stall_cycles`
- `overall_utilization = macs / (total_cycles · H · W)`
- `bandwidth_utilization = 字节数 / (total_cycles · bytes_per_cycle)`
- `achieved_gops = ops / total_time_ns`

`mapping_efficiency` 与 `compute_utilization` 直接来自 demand 矩阵的逐 fold 平均
（与 SCALE-Sim 报告同口径），`compute_cycles` 是 demand 矩阵最后一行对应的 0 基
下标。

## 错误处理

`Error::Dram(String)` 表示 DRAM 配置加载失败或请求长时间无法完成。配置路径无效、
YAML 缺少必需字段都会返回该错误。
