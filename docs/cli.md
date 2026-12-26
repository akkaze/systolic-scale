# 命令行

> 本页是所有命令与旋钮。每个旋钮在模型里改变什么，见[三种架构总览](implementations.md)
> 下的[脉动阵列](systolic.md)/[MX](mxcore.md)/[外积](outer.md)三页，以及
> [片上](onchip-parallelism.md)/[片外](memory-parallelism.md)两页。

```
tensorcore <COMMAND>
```

| 命令      | 说明                                  |
|-----------|---------------------------------------|
| `gemm`    | 仿真一个 GEMM `C[M,N] += A[M,K]·B[K,N]` |
| `conv`    | 仿真卷积，经 im2col 转为 GEMM          |
| `presets` | 列出内置架构模板                       |

## 通用参数

| 参数              | 默认值                    | 说明                               |
|-------------------|---------------------------|------------------------------------|
| `--preset`        | 无                        | 架构模板名（见 `presets`）          |
| `--scale-config`  | 无                        | `.cfg`（INI），作为配置基线        |
| `--dram`          | `configs/ddr4_2400.yaml`  | Ramulator YAML 配置                |
| `--dram-channels` | `0`（沿用 YAML）           | DRAM 通道数：复制 YAML 的 `controllers` 列表，须为 2 的幂 |
| `--dram-interleave-bits` | 无（沿用 YAML）    | 覆盖 `channel_mapper.interleave_bits`（每 $2^k$ 条 cache line 换通道） |
| `--height`        | 模板值 / 16               | 脉动阵列行数 / 外积 tile 行数（outer 默认 32） |
| `--width`         | 模板值 / 16               | 脉动阵列列数 / 外积 tile 列数（outer 默认 32） |
| `--dataflow`      | 模板值 / `ws`             | `ws`\|`os`\|`is`\|`ws-os`\|`as-os`\|`rs`\|`ws-is` |
| `--sram-kb`       | 模板值 / 256              | 片上缓冲（KiB）                     |
| `--datapath`      | 模板值 / `fp32`           | PE 数据通路（激活×权重→累加器）     |
| `--bytes-per-cycle` | 模板值 / 64             | 总线带宽（B/DRAM 周期）             |
| `--no-double-buffer` | 关闭                   | 关闭预取与计算重叠                  |
| `--stream-writeback` | 关闭                    | 输出 cache line 算完最后一次更新即写回 DRAM，与计算重叠 |
| `--json`          | 关闭                      | 以 JSON 输出统计                    |

显式参数**覆盖**模板中的对应字段，其余字段沿用模板。

## 片上并行 `--sram-banks` / `--layout` / `--clusters` / `--split`

默认是「容量 + 单阵列」模型（与已发布的数据一致）；下面四个旋钮把模型扩展成
逻辑多通道 SRAM、通道化张量布局与多计算集群，含义见
[片上并行与张量布局](onchip-parallelism.md)。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--sram-banks` | `0`（关闭） | SRAM 逻辑通道（bank）数 $N_b$；`0` 表示只按容量建模 |
| `--sram-bank-width` | `16` | 每个 bank 的字宽 $W_b$（字节），建议取 $\tau\cdot b$ |
| `--sram-ports` | `1` | 每个 bank 每拍能服务的字数 $P_p$ |
| `--layout` | `contiguous` | `contiguous`（连续串行）；`channel[:tau]`（通道分块，对应 PE 列组向量）；`token[:tau]`（token 分块，对应 PE 行组向量）；`skewed[:tau]`（通道分块并对 token 做相位旋转，对应对角波前）。裸写分块名时逐操作数自动 $\tau=W_b/b$，`:<tau>` 固定宽度 |
| `--clusters` | `1` | 计算集群数 $P$，共享同一条片外带宽 |
| `--split` | `n` | 集群切分轴：`m`（权重按集群复制）/ `n`（激活复制）/ `k`（partial 归约） |

```bash
# 8 个逻辑 bank、16 B 字宽，通道化布局 τ=8，4 集群按 N 切
tensorcore gemm --m 128 --n 2048 --k 2048 --height 32 --width 32 \
    --dram-channels 8 \
    --sram-banks 8 --sram-bank-width 16 --layout channel:8 \
    --clusters 4 --split n
```

## 归约 `--reduction` / `--adder-trees` / `--adder-fanin`

`--split k` 之后每个集群手里都有一份同形状的 partial $C$，必须有人把它们加
起来。加法树只放在 partial 相遇的那个边界上，**不是每个集群各有一棵**：集群只
是把 partial 流进这个共享的合并单元，因此树的数量与集群数无关。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--reduction` | `dram` | `dram`（每份 partial 写回再读一次）或 `tree`（片上归约） |
| `--adder-trees` | `1` | 边界上的加法树数量 $T_{trees}$ |
| `--adder-fanin` | `2` | 每棵树的输入端口数 $f$；也可写成 `tree:4x8` |

代价按级累加：第 $k$ 级要合并 $c_k$ 份 partial（$c_0=P$，
$c_{k+1}=\lceil c_k/f\rceil$），每级需要 $\lfloor c_k/f\rfloor$ 次树操作，
所以归约周期是

$t_{reduce}=\sum_k \left\lceil \frac{M N \lfloor c_k/f \rfloor}{T_{trees}} \right\rceil$

$P=8$ 的一棵两输入树是三级（4+2+1 次操作）；换成 4 输入树只要两级（2+1 次），
宽 fan-in 省操作但加宽端口。片上树只有在 $P+1$ 份 partial 同时放得下时才可用，
放不下会自动回退到 DRAM，并在报告的 `reduction note` 里说明原因。

## 实现选择 `--impl` 与 family 参数

`--impl` 选**大实现**，其余参数按 family 生效（用错 family 会直接报错，见
[三种架构总览](implementations.md)）。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--impl` | `systolic` | `systolic`（脉动阵列）、`mxcore`（微缩放核）或 `outer`（广播式外积） |
| `--vector-size` | `32` | MX 点积深度，等于一个 MX block |
| `--npe` | `32` | MX 并行点积单元数，等于输出 tile 列宽 |
| `--reuse` | `64` | MX A 行复用因子，等于输出缓冲槽位数 |
| `--pipe-regs` | MX `4` / outer `0` | MX 弹性流水线输入级数，或外积固定 MAC 结果延迟；outer 的 0 表示同拍结果 |
| `--mx-format` | — | MX 元素格式：`fp8`(E5M2) / `fp8alt`(E4M3) / `fp6`(E3M2) / `fp6alt`(E2M3) / `fp4`(E2M1)。这是**格式**参数，三族通用 |
| `--block-size` | `32` | 共享一个 `E8M0` 缩放因子的元素个数。格式参数，三族通用 |
| `--tcdm-bits` | `512` | TCDM 总线宽度（仅 mxcore） |
| `--no-quantize` | 关 | 结果保留累加器格式，而不是按操作数格式写回。格式参数，三族通用 |

`--mx-format` / `--block-size` / `--no-quantize` 描述的是**元素格式**，不是架构，
因此对三族都生效：脉动阵列和广播外积一样可以流式读取 fp4 操作数、按 block 计缩放
字节。只有几何类参数才绑定 family——`--vector-size` 等属于 mxcore、`--dataflow` 等
属于 systolic。

```bash
# MXCore 32x32，FP4 操作数，128 立方 GEMM
tensorcore gemm --impl mxcore --m 128 --n 128 --k 128 --mx-format fp4

# 模板同样覆盖另一族
tensorcore gemm --preset mxcore-16x64 --m 256 --n 256 --k 256

# 广播外积：默认 32x32，可覆盖为 16x64 并指定 7 拍固定结果延迟
tensorcore gemm --preset outer-32x32 --height 16 --width 64 --pipe-regs 7 \
    --m 128 --n 128 --k 128

# 格式与架构正交：脉动阵列、广播外积同样跑 MX 格式
tensorcore gemm --m 128 --n 128 --k 128 --datapath fp4-e2m1
tensorcore gemm --impl outer --m 128 --n 128 --k 128 --mx-format fp4
```

外积的发射公式与广播扇出见[广播外积](outer.md)，三族周期公式的差异见
[三种架构总览](implementations.md)。

## 数据通路 `--datapath`

激活、权重、累加器三者的元素类型**相互独立**，因此可以表达混合精度。命名变体覆盖
常见场景，`a:w:c` 形式可完全自定义：

| 写法 | 激活 | 权重 | 累加器 | 典型用途 |
|------|------|------|--------|----------|
| `fp32` | fp32 | fp32 | fp32 | 基准 |
| `fp16` | fp16 | fp16 | fp32 | 通用训练/推理 |
| `int8` | int8 | int8 | int32 | 全整数量化 |
| `fp16xint4` | fp16 | int4 | fp32 | **量化 LLM decode**（权重 4bit） |
| `int8xint4` | int8 | int4 | int32 | W4A8 量化 |
| `fp4-e2m1` | fp4 | fp4 | fp32 | MX W4A4（等价于 `fp4-e2m1:fp4-e2m1:fp32`） |
| `bf16:int4:fp32` | bf16 | int4 | fp32 | 自定义（`a:w:c` 三部分独立） |

元素类型关键字：`fp32`、`fp16`、`bf16`、`int32`、`int8`、`int4`（可缩写为
`f32`/`f16`/`i32`/`i8`/`i4`），以及 MX 格式 `fp8`(`fp8-e5m2`)、`fp8alt`
(`fp8-e4m3`)、`fp6`(`fp6-e3m2`)、`fp6alt`(`fp6-e2m3`)、`fp4`(`fp4-e2m1`)。自定义
格式支持 `x`、`-`、`:` 三种分隔符，例如 `fp16xint4xfp32`、`fp16-int4-fp32`、
`fp16:int4:fp32` 等价；MX 名字本身带 `-`，因此三段式请用 `:`，如
`fp4-e2m1:fp8-e5m2:fp32`。

时序模型按**位**计算 cache line 占用：int4 权重每元素仅 4 bit，一条 64 B line
可装 128 个权重元素，显著降低 DRAM 流量。MX 格式另加每 block（默认 32 个元素）
一个 `E8M0` 缩放字节；FP4 两元素挤一字节，FP6 不整除字节通道、按每元素 1 字节
占位。输出默认为累加器宽度，操作数是 MX 格式时按操作数格式量化写回
（`--no-quantize` 可关掉）。

`gemm` 的 `--m` 就是 decode 的 token 数：模板可以带一个默认 token 数
（`llm-mtp-decode` 为 4），此时 `--m` 可省略，显式给出则以 `--m` 为准。

## 示例

```bash
# 基础 GEMM
tensorcore gemm --m 1024 --n 1024 --k 1024

# LLM decode（ws-os）
tensorcore gemm --preset llm-decode --m 1 --n 4096 --k 4096

# MTP decode：token 数默认为 4，可用 --m 覆盖
tensorcore gemm --preset llm-mtp-decode --n 4096 --k 4096
tensorcore gemm --preset llm-mtp-decode --m 8 --n 4096 --k 4096

# 覆盖模板参数：32x8 阵列、512KiB、混合数据流
tensorcore gemm --preset scale-ws \
    --height 32 --width 8 --sram-kb 512 --dataflow ws-os \
    --m 512 --n 512 --k 512

# 混合精度：fp16 激活 × int4 权重 → f32 累加器（量化 LLM decode）
tensorcore gemm --preset llm-decode --datapath fp16xint4 \
    --m 1 --n 4096 --k 4096

# 完全自定义数据通路：bf16 激活、int4 权重、fp32 累加器
tensorcore gemm --datapath bf16:int4:fp32 --m 128 --n 128 --k 128

# 卷积：56x56x64，3x3 卷积核，64 个输出通道
tensorcore conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3

# 使用 .cfg 配置（INI）
tensorcore gemm --scale-config configs/scale_example.cfg --m 1 --n 1024 --k 1024

# JSON 结果（便于脚本处理）
tensorcore gemm --preset llm-decode --m 1 --n 1024 --k 1024 --json
```

## 批量 GEMV `--batch` / `--weights`

`--batch B` 把同一个 GEMM 形状连跑 `B` 次，`--weights` 决定这 `B` 次之间权重怎么来：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--batch` | `1` | 批次数量 |
| `--weights` | `shared` | `shared`：`B` 批共用一份权重（token 批 / MTP）；`per-batch`：每批一份（grouped GEMM，例如 MoE 的多个专家） |

```bash
# 4 个 token 过同一份权重
tensorcore gemm --preset llm-decode --m 1 --n 4096 --k 4096 --batch 4

# 4 组各自的权重
tensorcore gemm --preset llm-decode --m 1 --n 4096 --k 4096 --batch 4 --weights per-batch
```

`--batch B` 与 `--m B` 不是一回事：`--m B` 是一次 GEMM 的 `B` 行输出，权重 tile 在
同一次 GEMM 里天然被复用；`--batch B` 是 `B` 次独立 GEMM、周期逐次累加，权重能不能
复用取决于它上一批结束后**是否还留在片上**。

引擎在批次之间不重建：片上缓冲、钉在阵列里的行、DRAM 后端及其累计周期全部延续，
只有单次 GEMM 的记账（输出集合、流量计数、bank 峰值）重置。于是：

- `shared` 的收益取决于权重装不装得下：装得下时第 2 批起几乎不读 DRAM
  （1024×1024 fp32 权重 + 足够大的缓冲下，每批周期会从 176 k 掉到 36 k）；装不下时
  每批都要重新流一遍，结果与 `per-batch` 相同。
- `per-batch` 每批都会清掉阵列里钉住的行，每批都是冷启动。
- MX 与外积是解析 tile 循环、没有跨批缓存，`shared` 在它们身上不省流量，报告会注明。

报告逐批给出 cycles / compute / stall / GOPS / DRAM 字节，再给合计与每批周期的最小、
最大值；`--json` 另外输出 `batches`、`share_weights`、`per_batch[]` 与 `totals`。

## topology：多层工作负载

`topology` 子命令读取一份 CSV，每行一层 GEMM，共享同一套架构参数：

```csv
layer,m,n,k
fc1,512,512,512
fc2,512,512,512
projection,1,1024,1024
```

- 表头可省略；空行与 `#` 注释被忽略；
- 维度列必须是正整数，可选第 5 列 `N:M` 稀疏度（当前仅解析，不改变计算量）。

```bash
tensorcore topology --preset llm-decode --file configs/topology_example.csv
```

输出每层的周期/时间/GOPS，以及总周期、总 MAC、DRAM 流量与整体利用率。

```d2
rows: topology.csv {
  grid-rows: 1
  grid-columns: 3
  grid-gap: 18

  fc1: "fc1\n512×512×512"
  fc2: "fc2\n512×512×512"
  proj: "projection\n1×1024×1024"
}
```

经过 `topology` 子命令后，每层使用同一份架构参数独立仿真，再把计数相加：

```d2
direction: down

topo: 拓扑层 {
  l1: fc1
  l2: fc2
  l3: projection
}

runs: 逐层仿真 {
  r1: 仿真 1
  r2: 仿真 2
  r3: 仿真 3
}

agg: 汇总 {
  style.fill: transparent
  style.stroke: "#0d9488"
  t: 总周期 / 总 MAC / 总流量
}

topo.l1 -> runs.r1
topo.l2 -> runs.r2
topo.l3 -> runs.r3
runs.r1 -> agg
runs.r2 -> agg
runs.r3 -> agg
```

## .cfg 配置兼容

`--scale-config` 直接读取 `.cfg`，识别以下键（其余键忽略）：

| 段 | 键 | 作用 |
|----|----|------|
| `[general]` | `run_name` | 运行名（仅展示） |
| `[architecture_presets]` | `ArrayHeight` / `ArrayWidth` | 阵列尺寸 |
| `[architecture_presets]` | `ifmapsramszkB` / `filtersramszkB` | 求和后作为单一 SRAM 容量 |
| `[architecture_presets]` | `Dataflow` | `ws` / `os` / `is` / `ws-os` |
| `[architecture_presets]` | `Bandwidth` | `InterfaceBandwidth = USER` 时的带宽 |
| `[run_presets]` | `UseRamulatorTrace` | 本工具始终使用 Ramulator，仅记录 |

`--scale-config` 与 `--preset` 互斥；显式参数仍然优先。

## JSON 字段

```
m, n, k                 问题规模
array_height/width      阵列尺寸
dataflow                数据流
folds                   fold 数（阵列尺寸的输出块）
macs, ops               MAC / 运算数
compute_cycles          计算周期（demand 矩阵行数 − 1，SCALE-Sim 口径）
stall_cycles            访存停顿周期
sram_cycles             bank 冲突多出来的周期
layout_conversion_bytes 通道化布局的一次性搬运字节数
layout_conversion_cycles 搬运周期（计入总量）
total_cycles            compute + stall + sram + layout 转换
total_time_ns           总时间（由 tCK 换算）
clusters, split         集群数与切分轴
sram_banks, sram_bank_width_b, layout  并行结构参数快照
dram_read_bytes/requests
dram_write_bytes/requests
dram_channels           通道数（= controllers 列表长度）
dram_interleave_bits    交错粒度
dram_channel_read_bytes 每通道读字节（按地址位反推，可验证布局是否喂均匀）
dram_channel_write_bytes 每通道写字节
sram_ifmap_reads        ifmap SRAM 读次数
sram_filter_reads       filter SRAM 读次数
sram_ofmap_writes       ofmap SRAM 写次数
sram_hits, sram_misses  SRAM 行命中 / 缺失
sram_conflicted_rows    发生 bank 冲突的拍数
sram_peak_bank_load     单拍内最忙 bank 的请求数
mapping_efficiency      映射效率（逐 fold 平均）
compute_utilization     计算利用率（逐 fold 平均）
overall_utilization     整体利用率 MACs/(总周期·PE 数)
bandwidth_utilization   带宽利用率
achieved_gops           等效吞吐（GOPS）
```
