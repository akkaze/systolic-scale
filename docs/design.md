# 设计

> 本页是源码结构与周期记账细节；三种架构见[总览](implementations.md)，脉动的周期公式见
> [脉动阵列](systolic.md)，逐数据流的阵列映射见[数据流与架构模板](dataflows.md)。

## 源码结构

三个实现族各占一个目录，共享的存储部件与数据通路放在它们之上：
`config/systolic/`、`config/mx/`、`config/outer/` 只描述各自的参数与模板，
`sim/systolic/`、`sim/mx/`、`sim/outer/` 只放各自的时序模型，
`stats/` 里族特有的明细（`mx.rs` / `outer.rs`）也同样分开。

```text
src/
  lib.rs            一次仿真入口 simulate() / 公共类型导出
  main.rs           二进制薄壳 → cli::run()
  cli/
    mod.rs          子命令分发
    args.rs         clap 参数与配置解析（模板 / SCALE cfg / 覆盖）
    report.rs       文本与 JSON 输出
  config/
    mod.rs          Implementation 树 / MemoryConfig / SimConfig（三族共用）
    datapath.rs     PE 数据通路：激活/权重/累加器元素类型
    memory.rs       SramConfig（逻辑通道）、TensorLayout、SplitAxis
    systolic/       脉动阵列族
      mod.rs        ArrayConfig（几何 + 数据流 + 集群）
      dataflow.rs   数据流枚举与解析
      presets.rs    参数化架构模板
      scale_ini.rs  .cfg（INI）兼容读取
    mx/             MX 张量核族
      mod.rs        MxConfig / MxFormat（MX 元素格式与 E8M0 换算）
      presets.rs    MXCore 模板
    outer/          广播外积族
      mod.rs        OuterProductConfig（tile 几何 + 固定 MAC 延迟）
      presets.rs    广播外积模板
  sim/
    mod.rs          按族分发 run()、Error、对外导出
    systolic/
      mod.rs        对外导出 Simulator
      engine.rs     demand 逐行驱动与周期记账
      cluster.rs    多集群切分（M / N / K）与复制因子
      operands.rs   算子矩阵（ndarray，元素 id 即地址）
      schedule.rs   demand 矩阵骨架（ws / os / is）与 fold 统计
      compute/
        arithmetic.rs Arithmetic trait（混合精度乘加）与元素类型 F16/I4
        pe.rs         Pe<Arithmetic> 抽象 + gemm/dot 功能计算
    mx/mod.rs       MXCore tile 循环（解析式）
    outer/mod.rs    广播外积：发射槽 + 固定 MAC 延迟
    memory/         存储部件（三族共用）
      dram.rs           Ramulator 交互式驱动（按地址统计每通道流量）
      dram_config.rs    通道数 / 交错粒度改写 YAML（--dram-channels）
      layout.rs         元素 id → 地址：连续串行 / 通道化布局
      sram/
        mod.rs          片上缓冲：容量 + LRU + 逐拍 bank 冲突打分
        banks.rs        逻辑通道（bank 数 / 字宽 / 端口）与冲突代价
        lru.rs          64 B 行粒度的 LRU
      read_buffer.rs    读请求计数
      write_buffer.rs   写请求计数
  stats/
    mod.rs          汇总统计 Stats 与派生指标
    mx.rs           MX 明细（tile 循环、beat 数、算子字节）
    outer.rs        广播外积明细（发射槽、扇出、总线宽度）
  workload/
    gemm.rs / conv.rs 工作负载描述
```

## 周期记账

阵列侧按 SCALE-Sim 的 demand 矩阵记账：算子先折叠成 fold、再做 skew，
`-1` 表示该拍该端口空闲（bubble），**每一行 demand 恰好一拍**。

```d2
direction: down

fold: 单个 fold {
  style.fill: transparent
  style.stroke: "#2dd4bf"

  operands: 取 fold 内的算子块
  pipe: 插入流水填充 / 排空 bubble
  skew: 按列错开（skew）
  operands -> pipe -> skew
}

mem: 内存侧 (每个周期) {
  style.fill: transparent
  style.stroke: "#f472b6"

  miss: 行内未命中 → issue
  tick: tick() 推进 1 周期
  done: take_completions()
  miss -> tick -> done
}
```

每个 fold 的三张矩阵行数相同：

```
cycles_this_fold = rows + cols - 1        // 参与 mapping efficiency / compute util
compute_cycles   = demand_rows - 1        // SCALE-Sim 口径（最后一行下标）
```

- 每行只需把未命中的元素行注入 Ramulator；命中不产生 DRAM 流量。
- 请求异步注入，`tick()` 与 demand 行一一对应；队列满导致的拒绝、以及末尾
  排空时间计入 `stall_cycles`。
- `--no-double-buffer` 时每行结束即 `wait` 该行请求，把延迟显式暴露成 stall。

## 延迟公式

阵列尺寸 $H \times W$，GEMM 为 $M \times N \times K$。总周期拆成计算与停顿两部分：

```
total_cycles = compute_cycles + stall_cycles
```

### 计算周期（demand 矩阵行数）

三张 demand 矩阵行数相同，每一行对应一拍。`compute_cycles = rows - 1`
（SCALE-Sim 用 0-based 末周期下标）。七种数据流在底层复用三套骨架函数
（`schedule::ws` / `schedule::os` / `schedule::is`），驻留策略不同但周期数
公式相同，只影响 DRAM 流量：

| 数据流  | 骨架 | 折叠方向（行/列） | 单 fold 周期     | fold 数                              |
|---------|------|-------------------|------------------|--------------------------------------|
| `ws`    | ws   | K / N             | 2H + M + W - 2   | ceil(K/H) · ceil(N/W)                |
| `ws-os` | ws   | K / N             | 2H + M + W - 2   | ceil(K/H) · ceil(N/W)                |
| `ws-is` | ws   | K / N             | 2H + M + W - 2   | ceil(K/H) · ceil(N/W)                |
| `os`    | os   | M / N             | K + H + W - 2    | ceil(M/H) · ceil(N/W)                |
| `rs`    | os   | M / N             | K + H + W - 2    | ceil(M/H) · ceil(N/W)                |
| `is`    | is   | K / M             | 2H + N + W - 2   | ceil(K/H) · ceil(M/W)                |
| `as-os` | is   | K / M             | 2H + N + W - 2   | ceil(K/H) · ceil(M/W)                |

总计算周期：

```
compute_cycles = folds * cycles_per_fold - 1
```

### 停顿周期（DRAM）

逐行统计未命中的 cache line，行末批量发 DRAM 读，把队列注入与完成等待的
DRAM 周期按 `mem_clock_ratio` $R$ 折算回阵列周期：

```
stall_cycles = (1/R) * sum_row[ queue(r_row * L) + wait(r_row) ]
             + flush / R
             + writeback / R
```

- $r_{\text{row}}$：该行未命中的 cache line 数；$L$：单 line 字节数；
- `queue()`：Ramulator 注入队列的 stall；`wait()`：等待该行请求完成；
- 末尾 `flush()` 排空所有在途请求，ofmap 整体写回一次；`--stream-writeback`
  则改为每条输出 cache line 在最后一次更新后立即写回，与后续计算重叠。

### 片上 SRAM

`Sram::access()` 只返回 hit/miss，**命中不占周期**，未命中才触发上面的
DRAM stall。因此默认（`--sram-banks 0`，容量模型）下：

```
SRAM hit latency  = 0
SRAM miss latency -> DRAM latency (Ramulator)
```

打开 `--sram-banks N --sram-bank-width Wb --sram-ports Pp` 后，模型变成
**逻辑多通道**：地址先折算到 bank（`addr / Wb % N`），同一拍同一 bank 的多个
字按 `ceil(load / Pp)` 折算周期，一拍取最忙的 bank：

```
row_cycles      = max_b ceil(load_b / Pp)          // 至少 1
sram_cycles    += row_cycles - 1                   // 冲突多出来的拍
conflicted_rows += (row_cycles > 1)
```

同一拍里落在**同一个 16 B 字**上的多个元素只算一次访问（阵列广播），因此
冲突判据是「不同 bank 字的个数」，不是元素个数。

### 布局与转换

布局与阵列的地址生成器一一对应，不再使用统一布局抽象。令 `r = id / cols`、
`c = id % cols`，`g = c / τ`，目前实现三种并行形式：

| 参数 | 地址生成 | 对应硬件并行方式 |
|------|----------|------------------|
| `channel[:tau]` | `[c/τ, ℓ, τ]` | 连续通道向量喂 PE 列组 |
| `token[:tau]` | `[ℓ/τ, c, τ]` | 连续 token 向量喂 PE 行组 |
| `skewed[:tau]` | 通道分块 + token 相位旋转 | 对角波前按通道组错相 |

```
channel: pid = (g * rows + r) * τ + c % τ
token:   pid = (r / τ * cols + c) * τ + r % τ
skewed:  pid = (g * rows + (r + g) % rows) * τ + c % τ
```

`--layout contiguous` 仍是连续串行地址。三种分块形式的不带 `tau` 写法都按操作数位宽自动
派生 $\tau=W_b/b$；显式 `:<tau>` 则固定分块宽度。重排不是免费的：入口算一次
`2 × 张量字节数` 的搬运，计入 `layout_conversion_bytes / layout_conversion_cycles`。

### 集群

`--clusters P --split {m,n,k}` 把 GEMM 切给 $P$ 个集群，每个集群跑
`div_ceil` 后的子 GEMM，再按复制因子注入 DRAM 流量：

| `split` | 权重复制 | 激活复制 | 额外流量 |
|---------|----------|----------|----------|
| `m` | $P$ 份 | 1 份 | 权重按集群各读一遍 |
| `n` | 1 份 | $P$ 份 | 激活按集群各读一遍 |
| `k` | 1 份 | 1 份 | 每集群写一份 partial，再读回归约 |

所有集群共享同一条 DRAM 带宽，所以 `split m` 在 $P$ 大时会因为聚合流量
超过 $B_{agg}$ 而变慢（见 [片上并行与张量布局](onchip-parallelism.md) 第 3 节）。

### 时间换算

```
total_time_ns = total_cycles * tck_ns / mem_clock_ratio
```

## 片上缓冲

片上缓冲按**字节容量**做 LRU，粒度是 DRAM 事务大小（示例 DDR4 为 64 B）：

- 未被数据流固定的算子行按 LRU 装填、淘汰；命中不产生 DRAM 请求。
- 被固定的算子（见数据流表）只从 DRAM 取一次，且不占缓冲容量。
- 部分和默认经过缓冲（`is`/`os` 等），`as-os` 则留在阵列内，最后统一写回。

## 数据通路与元素位宽

PE 的三个操作数——激活、权重、累加器——的元素类型由 `Datapath` 独立指定，
因此可以表达 **fp16 激活 × int4 权重 → f32 累加器** 这类混合精度路径。
时序模型按**位**而非字节计算 cache line 占用：

```
cached_line = (elem_id * elem_bits) / line_bits
```

其中 `line_bits = line_bytes * 8`（示例 DDR4 为 512 bit）。这意味着：

- int4 权重每元素仅 4 bit，一条 64 B line 可装 **128** 个权重；
- 三种操作数可以有不同位宽，ifmap 用 `act_bits`、filter 用 `weight_bits`、
  ofmap 用 `acc_bits` 分别记账；
- 输出（ofmap 写回）恒为累加器宽度，例如 `fp16xint4` 的 ofmap 仍按 4 B/元素
  计算写回流量。

`MemoryConfig` 通过 `act_bits()` / `weight_bits()` / `acc_bits()` 暴露位宽，
`Datapath::Custom(a, w, c)` 允许三者完全自定义。

## 请求与地址

一次 demand 行里所有未命中的行合并成一次 `issue`，按 Ramulator 的事务大小
（示例 DDR4 为 64 B）拆成若干请求，地址从单调递增的 arena 分配，
保证请求之间不重叠。

```d2
shape: sequence_diagram

engine: 仿真引擎
array: 脉动阵列
dram: 内存系统

engine -> dram: issue(miss_lines × line_bytes, tag)
dram -> dram: send(req) / tick()
engine -> array: 下一行 demand（1 周期）
dram -> engine: take_completions()
engine -> engine: 队列拒绝 → stall_cycles++
engine -> dram: flush() 等待全部完成
```

```d2
direction: down

miss: 行内未命中 {
  shape: oval
  style.fill: transparent
  style.stroke: "#f59e0b"
}
split: 按 tx_bytes 拆分
queue: send() 入队
full: 队列满?
tick: tick()
wait: 等待完成
stall: stall_cycles++

miss -> split -> queue -> full
full -> tick: 是
tick -> queue: 重试
full -> wait: 否
wait -> stall: 未完成
```
