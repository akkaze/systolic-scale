# 数据通路与混合精度

> 本页讲位宽如何进入时序与流量；`Arithmetic` / `Pe` 的接口签名见 [Rust API](api.md)，
> 数据流与驻留策略见[数据流与架构模板](dataflows.md)，MX 格式的用法见
> [MX tensor core](mxcore.md)。

PE 的三个操作数——**激活（A）**、**权重（B）**、**累加器（C）**——的元素类型
相互独立，因此可以表达量化 LLM decode 中常见的 **fp16 激活 × int4 权重 → f32
累加器**路径。数据通路是元素位宽的唯一来源，时序模型按位计算 cache line
占用与 DRAM 流量。

## 三个操作数，三种位宽

```d2
direction: down

pe: PE 乘加单元 {
  style.fill: transparent
  style.stroke: "#2dd4bf"

  mul: × {
    style.fill: transparent
    style.stroke: "#f59e0b"
  }
  acc: + (累加器) {
    style.fill: transparent
    style.stroke: "#38bdf8"
  }
  mul -> acc
}

a: "激活 A\n{act}" {
  shape: cylinder
  style.fill: transparent
  style.stroke: "#94a3b8"
}
b: "权重 B\n{weight}" {
  shape: cylinder
  style.fill: transparent
  style.stroke: "#94a3b8"
}
c: "输出 C\n{acc}" {
  shape: hexagon
  style.fill: transparent
  style.stroke: "#38bdf8"
}

a -> pe.mul
b -> pe.mul
pe.acc -> c
```

`Datapath` 枚举为常见路径提供命名变体，`Custom(a, w, c)` 允许三者完全独立：

| 变体 | 激活 | 权重 | 累加器 | 典型用途 |
|------|------|------|--------|----------|
| `Fp32` | fp32 (32b) | fp32 (32b) | fp32 (32b) | 基准 |
| `Fp16` | fp16 (16b) | fp16 (16b) | fp32 (32b) | 通用推理 |
| `Int8` | int8 (8b) | int8 (8b) | int32 (32b) | 全整数量化 |
| `Fp16xInt4` | fp16 (16b) | int4 (4b) | fp32 (32b) | **W4A16 量化 decode** |
| `Int8xInt4` | int8 (8b) | int4 (4b) | int32 (32b) | W4A8 量化 |
| `Custom(a,w,c)` | 任意 | 任意 | 任意 | 自定义 |

`Datapath` 可从字符串解析：`fp16xint4`、`int8xint4`，或自定义形式
`bf16:int4:fp32`（分隔符支持 `x`、`-`、`:`）。

### MX 元素格式

微缩放（MX）格式不是第三个 family，而是 datapath 的一种元素类型：`fp8-e5m2`、
`fp8-e4m3`、`fp6-e3m2`、`fp6-e2m3`、`fp4-e2m1`。每个 block（`--block-size`，
默认 32 个元素）共享一个 `E8M0` 缩放字节。`ElemWidth` 把「格式 + block」翻译成
元素真正占用的线宽与缩放开销：

| 元素格式 | 数据位宽 | 线上占用 | 每 block 缩放 |
|----------|----------|----------|----------------|
| `fp8-e5m2` / `fp8-e4m3` | 8 bit | 8 bit | 1 B |
| `fp6-e3m2` / `fp6-e2m3` | 6 bit | 8 bit（不整除字节通道，按 1 字节占位） | 1 B |
| `fp4-e2m1` | 4 bit | 4 bit（两元素挤一字节） | 1 B |

因此格式与架构**正交**：`--impl systolic --datapath fp4-e2m1`、`--impl outer
--mx-format fp4`、`--impl mxcore --mx-format fp8alt` 都是合法组合。三族的 cache
line 占用、DRAM 流量、split-K partial 与结果写回都从 `MemoryConfig::widths()` 取
宽度，不含任何「某族专属格式」的分支。

单独写一个 MX 格式等价于 `格式:格式:fp32`；混合格式用三段式，例如
`fp4-e2m1:fp8-e5m2:fp32`（权重 fp4、激活 fp8、fp32 累加器）。默认结果按操作数
格式量化写回（每个 block 再带一个缩放字节），`--no-quantize` 改为累加器格式。

## 对时序模型的影响

引擎按**位**计算 cache line 占用，而非按字节：

```
line_bits   = dram.tx_bytes() * 8      // 示例 DDR4: 64 B = 512 bit
cached_line = (elem_id * elem_bits) / line_bits
```

三个操作数分别使用自己的位宽：

| 操作数 | 位宽来源 | 用途 |
|--------|----------|------|
| ifmap (激活) | `widths().act` | 计算激活矩阵的 cache line 占用 |
| filter (权重) | `widths().weight` | 计算权重矩阵的 cache line 占用 |
| ofmap (输出) | `widths().result` | 输出写回字节数；默认等于累加器宽度 |

这带来的直接效果是 **int4 权重每元素仅 4 bit，一条 64 B line 可装 128 个权重元素**，
DRAM 读流量相比 fp16 再降一半。输出默认为累加器宽度（fp32 累加器 → 4 B/元素）；
操作数使用 MX 格式且未 `--no-quantize` 时，结果按操作数格式写回并额外携带缩放字节。

### 实测：GEMM 64×64×64，ws，16 KiB SRAM

| 数据通路 | DRAM 读 | DRAM 写 | 总周期 | 整体利用率 |
|----------|---------|---------|--------|------------|
| `fp32`       | 80 KB | 16 KB | 8 104 | 12.6% |
| `fp16`       | 40 KB | 16 KB | 4 855 | 21.1% |
| `fp16xint4`  |  8 KB | 16 KB | 3 477 | 29.5% |

DRAM 写恒为 16 KB（累加器 fp32，64×64×4 B），而读流量从 fp32 的 80 KB 降到
fp16xint4 的 8 KB——权重从 4 B 缩到 0.5 B，激活从 4 B 缩到 2 B。

## `Arithmetic` trait：功能计算的精度契约

时序模型只关心位宽与流量；功能正确性由 `Arithmetic` trait 描述，四个关联类型
对应 PE 数据通路的四个阶段：

```rust
pub trait Arithmetic {
    type A;      // 激活
    type B;      // 权重
    type Prod;   // 乘积
    type Acc;    // 累加器
    fn mul(a: A, b: B) -> Prod;
    fn add(acc: Acc, prod: Prod) -> Acc;
    fn mac(acc, a, b) -> Acc { add(acc, mul(a, b)) }  // 默认实现
}
```

内置实现与数据通路一一对应：

| 标记类型 | A | B | Acc | 说明 |
|----------|---|---|-----|------|
| `Fp32` | f32 | f32 | f32 | |
| `Fp16` | `F16` | `F16` | f32 | 乘积在 f32 中累加 |
| `Fp16xInt4` | `F16` | `I4` | f32 | W4A16 |
| `Int8xInt4` | i8 | `I4` | i32 | W4A8 |
| `Mx` | `MxElem` | `MxElem` | f32 | MX 元素：格式 + block 的 `E8M0` 缩放 |

### 元素类型

- **`F16(pub u16)`**：IEEE binary16，`from_f32`/`to_f32` 采用 round-to-nearest-even，
  正确处理 zero / inf / nan / denormal。
- **`I4(pub i8)`**：signed 4-bit，`I4::new(x)` 自动 clamp 到 `[-8, 7]`，
  提供 `to_i32` / `to_f32`。

### 功能 GEMM 示例

```rust
use tensorcore_sim::sim::{gemm, Fp16xInt4, F16, I4};

// A = [[1,2,3],[4,5,6]] (fp16), B = [[7,-8],[7,-8],[7,-8]] (int4)
let a = [F16::from_f32(1.0), F16::from_f32(2.0), F16::from_f32(3.0),
         F16::from_f32(4.0), F16::from_f32(5.0), F16::from_f32(6.0)];
let b = [I4::new(7), I4::new(-8), I4::new(7), I4::new(-8), I4::new(7), I4::new(-8)];
let c = gemm::<Fp16xInt4>(&a, &b, 2, 3, 2);
// C = [[42, -48], [105, -120]] (f32)
```

自定义数据通路只需实现 `mul` 与 `add`，`mac` 使用默认体，即可同时获得
`Pe<A>`、`gemm::<A>`、`dot::<A>`。

## 与数据流的正交性

数据通路（精度）与数据流（驻留策略）**完全正交**：任意 `Datapath` 可与任意
`Dataflow` 组合。驻留策略决定哪些操作数只读一次、占不占 SRAM 容量；数据通路
决定每个操作数占多少 bit。两者相乘才得到最终的 DRAM 流量。

元素**格式**同样与**架构**正交：MX 格式（连同它的 block 缩放）属于 datapath 与
memory，不属于 mxcore，所以脉动阵列、广播外积与 MX 核读的是同一套宽度。

例如 `as-os` + `fp16xint4` 是量化 LLM decode 的自然组合：激活驻留阵列、权重
以 4 bit 流式读取、部分和以 f32 原地累加。
