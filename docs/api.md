# Rust API

> 本页是 `tensorcore_sim` 的公开接口。功能计算的概念、位宽与混合精度见
> [数据通路与混合精度](datapath.md)，模型与公式见[三种架构总览](implementations.md)。

```rust
use tensorcore_sim::{
    simulate, simulate_batch, ArchPreset, BatchedGemm, Dataflow, Datapath, Gemm, Conv2d,
    Implementation, OuterProductConfig, SimConfig, Simulator, Stats, PRESETS,
};
```

## 一次调用

```rust
let stats = simulate(&cfg, Gemm::new(1024, 1024, 1024))?;
println!("{stats}");
```

`simulate` 按 `Implementation` family 分派到脉动、MX 或广播外积引擎，跑完一次
交互式 DRAM 仿真并返回 [`Stats`]。`Simulator` 仍可用于显式控制脉动 family。

## 分步控制

```rust
let mut sim = Simulator::new(cfg)?;      // 只建硬件：阵列、缓冲、DRAM
// ... 可在此做其他准备工作
let stats: Stats = sim.run(gemm)?;       // 跑一次 GEMM
```

`Simulator` 的硬件与单次 GEMM 是分开的：`new` 之后可以连续跑多次 `run_gemm`，
片上缓冲、钉在阵列里的行与 DRAM 后端都留在原地。批量 GEMV 直接建在这上面：

```rust
// 4 个 token 共用一份权重；false 则是每批一份权重
let batch = BatchedGemm::new(4, Gemm::new(1, 4096, 4096), true);
let per_batch: Vec<Stats> = simulate_batch(&cfg, &batch)?;
```

脉动 family 在批间不重建引擎，权重装得下时后续批次直接命中片上；MX 与外积是解析
tile 循环、没有跨批状态，因此每批都是冷启动。逐批与合计的数字见
[命令行](cli.md)的批量 GEMV 一节。

## 配置

```rust
use tensorcore_sim::{Dataflow, Datapath, Implementation, SimConfig};

let mut cfg = SimConfig::default();
if let Implementation::Systolic(array) = &mut cfg.implementation {
    array.height = 32;
    array.width = 16;
    array.dataflow = Dataflow::WS_OS;   // 或 "ws-os".parse()?
}
cfg.memory.sram_kb = 512;
cfg.memory.datapath = Datapath::Fp16;  // fp16 激活/权重, f32 累加器
cfg.memory.bytes_per_cycle = 128.0;
cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
cfg.double_buffer = true;
```

`MemoryConfig` 上有 `act_bits()` / `weight_bits()` / `acc_bits()` 三个访问器，
分别返回激活、权重、累加器的位宽；引擎按位计算 cache line 占用，因此 int4
权重天然以 0.5 字节参与流量统计。`elem_bytes()` 是遗留的激活字节数访问器
（向上取整），仅用于兼容。

三族真正读取的是 `MemoryConfig::widths()`：它返回 `OperandWidths { act, weight,
result, acc }`，每个都是 `ElemWidth`（线宽 + 共享缩放 block）。MX 格式的
`--block-size`（`MemoryConfig::block_size`）与结果是否量化
（`MemoryConfig::quantize_result`）也在这层，因此把格式挂到任意实现上都成立：

```rust
use tensorcore_sim::{Datapath, ElemType};

// 脉动阵列跑 fp4 操作数：结果按操作数格式写回，每 32 个元素一个缩放字节
cfg.memory.datapath = Datapath::Custom(ElemType::Fp4E2M1, ElemType::Fp4E2M1, ElemType::Fp32);
cfg.memory.block_size = 32;
let widths = cfg.memory.widths();
assert_eq!(widths.act.bits, 4);
assert_eq!(widths.act.block, 32);
assert_eq!(widths.result, widths.act, "量化结果写回按操作数格式");
```

广播外积使用自己的 family 配置，行列数与固定结果延迟都是普通字段：

```rust
use tensorcore_sim::{Implementation, OuterProductConfig};

cfg.implementation = Implementation::OuterProduct(OuterProductConfig {
    rows: 16,
    cols: 64,
    pipe_regs: 7,
});
```

## 架构模板

```rust
use tensorcore_sim::ArchPreset;

let t = ArchPreset::get("llm-decode").unwrap();
let mut cfg = t.to_config("configs/ddr4_2400.yaml");

// 模板只是默认值，任意字段都可以覆盖
if let tensorcore_sim::Implementation::Systolic(array) = &mut cfg.implementation {
    array.width = 32;
}
cfg.memory.sram_kb = 1024;
```

## 卷积

```rust
use tensorcore_sim::Conv2d;

let conv = Conv2d {
    h: 56, w: 56, c: 64, k: 64,
    r: 3, s: 3, stride: 1, padding: 0,
};
let gemm = conv.to_gemm();   // im2col 展开
let stats = simulate(&cfg, gemm)?;
```

## 类型关系（UML + 端口）

```d2
direction: down

SimConfig: {
  shape: class
  +implementation: Implementation
  +memory: MemoryConfig
  +double_buffer: bool
}

Implementation: {
  shape: class
  +Systolic(ArrayConfig)
  +MxCore(MxConfig)
  +OuterProduct(OuterProductConfig)
}

Simulator: {
  shape: class
  -cfg: SimConfig
  -policy: Compute
  -clustering: Clustering
  -dram: Dram
  -sram: Sram
  -layout: TensorLayout
  +run(gemm): Stats
  +run_batch(batch): Stats[]
}

Stats: {
  shape: class
  +total_cycles: u64
  +compute_utilization: f64
  +bandwidth_utilization: f64
}

SimConfig.implementation -> Implementation: family / variant
SimConfig.implementation -> Simulator.cfg: 几何/数据流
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
    pub compute_cycles: u64, pub stall_cycles: u64,
    pub sram_cycles: u64,
    pub layout_conversion_bytes: u64, pub layout_conversion_cycles: u64,
    pub total_cycles: u64,
    pub total_time_ns: f64,
    pub clusters: usize, pub split: String,
    pub sram_banks: usize, pub sram_bank_width_b: usize,
    pub layout: TensorLayout,
    pub dram_read_bytes: u64, pub dram_write_bytes: u64,
    pub dram_read_requests: u64, pub dram_write_requests: u64,
    pub sram_ifmap_reads: u64, pub sram_filter_reads: u64, pub sram_ofmap_writes: u64,
    pub sram_hits: u64, pub sram_misses: u64,
    pub sram_conflicted_rows: u64, pub sram_peak_bank_load: usize,
    pub mapping_efficiency: f64,
    pub compute_utilization: f64,
    pub overall_utilization: f64,
    pub bandwidth_utilization: f64,
    pub achieved_gops: f64,
}
```

`Stats` 实现了 `Display`（人读）与 `Serialize`（JSON）。派生指标在
`finalize` 中由原始计数器计算：

- `total_cycles = compute_cycles + stall_cycles + sram_cycles + layout_conversion_cycles`
- `overall_utilization = macs / (total_cycles · implementation.peak_macs_per_cycle)`
- `bandwidth_utilization = 字节数 / (total_cycles · bytes_per_cycle)`
- `achieved_gops = ops / total_time_ns`

脉动 family 的 `mapping_efficiency` 与 `compute_utilization` 来自 demand 矩阵的
逐 fold 平均（与 SCALE-Sim 同口径）；MX 与 outer 使用各自的 tile / 发射槽公式。
三者的 `compute_cycles` 都是最终结果的 0 基周期下标。

## 错误处理

`Error::Dram(String)` 表示 DRAM 配置加载失败或请求长时间无法完成。配置路径无效、
YAML 缺少必需字段都会返回该错误。

## 功能计算：`Arithmetic` trait 与 PE

除了时序仿真，`sim` 模块还暴露了一套**功能正确**的 GEMM/点积计算，用 `Arithmetic`
trait 描述 PE 的乘加行为，可用于验证混合精度结果或做单元测试。

```rust
use tensorcore_sim::sim::{gemm, dot, Arithmetic, Fp16xInt4, Fp32, F16, I4, Pe};

// 同质 fp32 GEMM
let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];   // 2x3
let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2 (row-major)
let c = gemm::<Fp32>(&a, &b, 2, 3, 2);
assert_eq!(c, vec![58.0, 64.0, 139.0, 154.0]);

// 混合精度：fp16 激活 × int4 权重 → f32 累加器
let a16 = [F16::from_f32(1.0), F16::from_f32(2.0), F16::from_f32(3.0),
           F16::from_f32(4.0), F16::from_f32(5.0), F16::from_f32(6.0)];
let b4 = [I4::new(7), I4::new(-8), I4::new(7), I4::new(-8), I4::new(7), I4::new(-8)];
let c = gemm::<Fp16xInt4>(&a16, &b4, 2, 3, 2);
// C[0,0] = 1*7+2*7+3*7 = 42; C[0,1] = 1*(-8)+2*(-8)+3*(-8) = -48
assert!(c.iter().zip([42.0, -48.0, 105.0, -120.0]).all(|(&x, e)| (x - e).abs() < 1e-2));
```

### `Arithmetic` trait

```rust
pub trait Arithmetic {
    type A;      // 激活类型
    type B;      // 权重类型
    type Prod;   // 乘积类型
    type Acc;    // 累加器类型
    fn zero() -> Self::Acc;
    fn mul(a: Self::A, b: Self::B) -> Self::Prod;
    fn add(acc: Self::Acc, prod: Self::Prod) -> Self::Acc;
    fn mac(acc: Self::Acc, a: Self::A, b: Self::B) -> Self::Acc {
        Self::add(acc, Self::mul(a, b))
    }
}
```

四个关联类型相互独立，因此 `Fp16xInt4` 的 `A = F16`、`B = I4`、`Acc = f32`。
内置实现：`Fp32`、`Fp64`、`I32`、`Fp16`、`Fp16xInt4`、`Int8xInt4`、`Mx`。
自定义只需实现 `mul` 与 `add`，`mac` 有默认体。

`Mx` 的元素类型是 `MxElem { format, bits, scale }`：格式与 block 的 `E8M0`
缩放都参与解码，`MxElem::value()` 给出乘法器看到的数值，因此三族的 MX 结果都能
用它做数值核对：

```rust
use tensorcore_sim::sim::{dot, Mx, MxElem};
use tensorcore_sim::MxFormat;

// fp4 的全部 16 个码值自点积：正负各半，平方和为 137（缩放 2^0）
let block: Vec<MxElem> = (0u8..16)
    .map(|bits| MxElem::new(MxFormat::Fp4E2M1, bits, 0x7f))
    .collect();
assert_eq!(dot::<Mx>(&block, &block), 137.0);
```

### `Pe` 与辅助函数

- `Pe<A: Arithmetic>::mac(a, b)`：向累加器写入一次乘加。
- `Pe::accumulator() -> A::Acc` / `Pe::reset()`：读取 / 清零累加器。
- `gemm<A>(a, b, m, k, n)`：完整 GEMM（B 为 k×n 行主序）。
- `dot<A>(a, b)`：单 PE 点积。

### 元素类型

| 类型 | 说明 | 关键方法 |
|------|------|----------|
| `F16(u16)` | IEEE binary16 | `from_f32` / `to_f32`（round-to-nearest-even） |
| `I4(i8)` | signed 4-bit，`new()` 自动 clamp 到 `[-8, 7]` | `to_i32` / `to_f32` |
