# 实现分层与阵列模型

> 本页回答：三族各自算什么、一拍算什么、算多少拍，以及利用率与带宽指标怎么来。
> 逐种数据流的映射见[数据流与架构模板](dataflows.md)，源码与记账细节见[设计](design.md)。

模拟器描述的是**一族矩阵乘法实现**，不是某一块阵列。实现由两层决定：外层是
**family（大实现）**，内层是这个 family 自己的**variant（小实现）**。把两层
分开，`as` / `ws` / `os` 才不会被拉平成和另一个引擎并列的名字。

| 层 | 取值 | 参数 |
|----|------|------|
| family | `systolic` | `--height` / `--width`，`--clusters`，`--split` |
|  | `mxcore` | `--vector-size` / `--npe` / `--reuse` / `--pipe-regs` / `--mx-format` / `--block-size` / `--tcdm-bits` |
|  | `outer` | `--height` / `--width` / `--pipe-regs`，以及通用的 `--datapath` |
| systolic 的 variant | `--dataflow` | `ws`、`os`、`is`，以及 `ws-os`、`ws-is`、`as-os`、`rs` 等组合 |
| mxcore 的 variant | 格式 + 形状 | `fp8`(E5M2) / `fp8alt`(E4M3) / `fp6`(E3M2) / `fp6alt`(E2M3) / `fp4`(E2M1) |
| outer 的 variant | 形状 + 固定延迟 | 任意非零 `rows × cols`；`pipe=0` 表示同拍结果 |

```text
Implementation
├── Systolic(ArrayConfig)             # 脉动阵列：height x width，demand 矩阵驱动
│   └── Dataflow                      # ws / os / is / as-os / ...
├── MxCore(MxConfig)                  # 微缩放 tensor core：vector_size x npe
│   └── MxFormat                      # MXFP8 / MXFP4 ...，32 元素共享 E8M0
└── OuterProduct(OuterProductConfig)  # 广播外积：rows x cols，本地累加
    └── pipe_regs                     # 固定 MAC 延迟，不是逐 tile 注水/排空
```

`--dataflow` / `--clusters` 只对 `systolic` 生效，`--vector-size` 等只对
`mxcore` 生效；`--height` / `--width` 由 systolic 与 outer 共用，`--pipe-regs`
由 mxcore 与 outer 共用。用错 family 会直接报错，而不是被悄悄忽略。

```bash
tensorcore gemm --m 128 --n 128 --k 128 --mx-format fp4 --impl mxcore
tensorcore gemm --preset mxcore-32x32 --m 256 --n 256 --k 256
tensorcore gemm --preset outer-32x32 --m 128 --n 128 --k 128
tensorcore presets        # 三个 family 的模板都会列出
```

## 三族共同的数学对象

三族算的是同一个矩阵乘法

$$
C[M,N]=A[M,K]\cdot B[K,N],\qquad
C_{ij}=\sum_{p=0}^{K-1}A_{ip}B_{pj}
$$

差别只在**怎么切分这个求和**：每个实现都把手上的 MAC 阵列铺到 `C` 的一个 tile
上，再把三个维度中的一个铺到时间（拍）上，剩下的维度送进阵列当数据流。因此每
一节都按同一顺序展开：先写它真正计算的式子，再写每拍算什么、算多少拍，最后才是
性能与代价分析。

| 记号 | 含义 |
|------|------|
| $H \times W$ | 脉动阵列的行 × 列 |
| $R \times C$ | 外积阵列的行 × 列（`--height` / `--width`） |
| $V$, $NPE$, $R_{\text{reuse}}$ | MX 的点积深度、并行点积单元数、A 行复用深度 |
| $P_c$ | 脉动阵列的集群数 |
| $b_A,b_W,b_C$ | 激活、权重、累加器位宽 |
| $p$ | MX 的打包因子（同一通道装几个元素） |
| $L$ | 一条 DRAM 事务的字节数（默认 64 B） |

## 脉动阵列（`systolic`）

### 计算全景

一个 $H\times W$ 的 MAC 阵列负责 `C` 的一个 $H\times W$ 分块，每个 PE 只累加
自己那一个输出元素的一段归约：

$$
C_{ij}\mathrel{+}=\sum_{p=p_0}^{p_1-1}A_{ip}B_{pj},
\qquad (i,j)\in\text{一个 }H\times W\text{ tile}
$$

数据流决定“哪一维铺在拍上”：`ws` 把 $K$ 铺在行、$N$ 铺在列、让 $M$ 流过；
`os` 把 $M,N$ 铺在阵列、让 $K$ 流过；`is` 把 $K,M$ 铺在阵列、让 $N$ 流过。

| dataflow | 阵列覆盖 | 流过 | fold 数 |
|---|---|---|---|
| `ws` | $K\times N$ | $M$ | $\lceil K/H\rceil\lceil N/W\rceil$ |
| `os` | $M\times N$ | $K$ | $\lceil M/H\rceil\lceil N/W\rceil$ |
| `is` | $K\times M$ | $N$ | $\lceil K/H\rceil\lceil M/W\rceil$ |

### 组织方式：每拍做什么、做多少拍

一拍就是 demand 矩阵的一行：$H$ 个激活从行端口进入、$W$ 个权重从列端口进入、
$W$ 个部分和离开。补零与 skew 之后三张矩阵等长，**每行恰好一拍**，所以一个满
fold 的拍数就是它的 demand 行数：

$$
R_{\text{ws}}=M+2H+W-2,\qquad
R_{\text{os}}=K+H+W-2,\qquad
R_{\text{is}}=N+2H+W-2
$$

其中 $H+W-2$ 是波前的注水与排空：`ws` / `is` 先把固定操作数装满阵列再流入另一
维，多付一份 $H$；`os` 两个操作数同拍流入。把各 fold 拼起来就是计算周期（0 基
下标，与 SCALE-Sim 报告一致）：

$$
T_{\text{compute}}=\sum_{f=1}^{F}R_f-1
$$

### 性能分析

峰值是每拍 $H\cdot W\cdot P_c$ 次 MAC（$P_c$ 为集群数）。因为尾 fold 有补零，
映射效率按 fold 取平均：

$$
\eta_{\text{map}}=\frac{1}{F}\sum_{f}\frac{\text{MAC}_f}{HW},\qquad
U_{\text{compute}}=\frac{1}{F}\sum_f\frac{\text{MAC}_f}{R_f HW},\qquad
U_{\text{overall}}=\frac{\text{MACs}}{T_{\text{total}}\cdot HW P_c}
$$

报告的总周期把阵列之外的四项一并记入：

$$
T_{\text{total}}=T_{\text{compute}}+T_{\text{stall}}+T_{\text{sram}}
+T_{\text{reduce}}+T_{\text{layout}}
$$

$T_{\text{stall}}$ 是片外等待，$T_{\text{sram}}$ 是 bank 冲突拉长的拍数，
$T_{\text{reduce}}$ 是 split-K 归约，$T_{\text{layout}}$ 是布局重排的一次性搬运。
访存侧没有 tile 级字节预算：每个 demand 元素映射成地址，按 $L$ 字节的行查片上
缓冲，命中不计，未命中才发一条 DRAM 读；被数据流 pin 住的算子只取一次，其余按
行列块重复。

## 广播式外积（`outer`）

### 计算全景

每拍把一对列向量乘成一张 $R\times C$ 的秩 1 更新，直接累加进本地输出 tile：

$$
C[:, :]\mathrel{+}=\mathbf{a}\,\mathbf{b}^{\top},
\qquad C_{ij}\mathrel{+}=a_i\,b_j
$$

整个 $K$ 就是这张外积的发射序列，因此

$$
C_{ij}=\sum_{p=0}^{K-1}a_i^{(p)}b_j^{(p)}
$$

每个 PE 只和自己那一个累加器打交道，操作数不沿 PE 链传递。

| 参数 | 含义 |
|------|------|
| `rows = --height` | 输出 tile 行数；每个激活广播到 `cols` 个 PE |
| `cols = --width` | 输出 tile 列数；每个权重广播到 `rows` 个 PE |
| `pipe_regs = --pipe-regs` | 固定 MAC 结果延迟；0 是理想的同拍结果 |
| `--datapath` | 激活、权重、累加器位宽，同时决定源总线位宽和 DRAM 流量 |

### 组织方式：每拍做什么、做多少拍

一拍 = 一次外积：$R$ 个激活沿行广播（每个供该行 $C$ 个 MAC 使用），$C$ 个权重
沿列广播（每个供该列 $R$ 个 MAC 使用），$R\cdot C$ 个累加器同拍更新。这是
**行/列内的空间复用**：$R=C=32$ 时，1 份激活同拍供该行 32 个 MAC 使用、1 份
权重同拍供该列 32 个 MAC 使用；扇出等于另一维（激活 $C$、权重 $R$），不是跨拍
保留操作数的时间复用。

输出 tile 固定，$M,N$ 切成 $\lceil M/R\rceil\lceil N/C\rceil$ 个 tile，每个
tile 走完 $K$ 拍：

$$
T_{\text{issue}}=\left\lceil\frac{M}{R}\right\rceil
\left\lceil\frac{N}{C}\right\rceil K,\qquad
T_{\text{compute}}=T_{\text{issue}}-1+R_{\text{pipe}}
$$

所有 tile 可以背靠背发射，$R_{\text{pipe}}$ 只在最后一次发射之后支付一次，不乘
tile 数——这是它和脉动阵列最本质的区别：没有波前，也没有逐 tile 的注水/排空。

### 性能分析

峰值是每拍 $R\cdot C$ 次 MAC；尾 tile 的浪费进映射效率，固定延迟进计算利用率：

$$
\eta_{\text{map}}=\frac{\text{MACs}}{T_{\text{issue}}\cdot RC},\qquad
U_{\text{compute}}=\frac{\text{MACs}}{(T_{\text{compute}}+1)\cdot RC}
$$

源侧总线宽度由几何推出：激活 $R\,b_A$、权重 $C\,b_W$，扇出分别是 $C$ 与 $R$
（$R=C=32$ 时才恰好都是 32）。物理上行列总线可以走正交金属层、交叉点分层避让，
不需要级间重定时链；代价是长距离广播、时钟树和布线功耗。

模型边界：`outer` 是这一类结构的解析模型，假设发射 initiation interval 为 1、
每个在途上下文都有独立累加状态，不复刻具体指令、多线程端口和 RAW 冒险；
`pipe_regs=0` 是理想同拍结果，`pipe_regs=n` 才是流水线真实延迟。

## MX tensor core（`mxcore`）

### 计算全景

一次点积 = 一个 MX block 的 $V$ 个元素相乘相加，块内元素共享一个 `E8M0` 指数：

$$
y_j=\sum_{e=0}^{V-1}s_A\,a_e\cdot s_B\,b_{j,e},
\qquad
C[R,N_{PE}]\mathrel{+}=A[R,K]\cdot B[K,N_{PE}]
$$

也就是说 `C` 被切成 $M/R_{\text{reuse}}\times N/N_{PE}$ 个输出 tile，每个 tile
内部再沿 $K$ 累加，累加器是 FP32。

| 参数 | 含义 |
|------|------|
| `vector_size` | 一次点积的元素个数，等于一个 MX block |
| `npe` | 并行点积单元数，等于输出 tile 列宽 |
| `reuse` | A 行复用因子，等于输出缓冲槽位数 |
| `pipe_regs` | 弹性流水线输入级数，构成每个 tile 的填充代价 |
| `src` / `block_size` | 元素格式与共享指数块大小，一起决定流宽度 |
| `quantize` | 出口是否把 FP32 结果量化回 MX 格式 |

### 组织方式：每拍做什么、做多少拍

一拍 = 一个 transport beat：$V$ 个激活和 $V\times N_{PE}$ 个权重流过，退休
$V\cdot N_{PE}\cdot p$ 次 MAC（$p$ 是打包因子，FP4 两个元素挤一条 8 bit 通道，
所以 $p=2$；FP6 按 1 元素 1 字节，$p=1$）。每个 tile 需要

$$
A_{\text{row}}=\left\lceil\frac{M}{R_{\text{reuse}}}\right\rceil,\quad
B_{\text{col}}=\left\lceil\frac{N}{N_{PE}}\right\rceil,\quad
I=\left\lceil\frac{K\cdot R_{\text{reuse}}}{V\cdot p}\right\rceil
\]

个 beat，外加弹性流水线的填充与每 tile 固定开销：

$$
T_{\text{compute}}=A_{\text{row}}B_{\text{col}}
\left(I+R_{\text{pipe}}+O_{\text{tile}}\right)-1
$$

`tile_overhead` 默认 0，需要吸收不建模的每 tile 代价时才设成正数；
`pipe_regs` 是每个 tile 都要重付一次的填充，这一点和脉动阵列的波前不同。

### 性能分析

峰值是 $V\cdot N_{PE}\cdot p$：一个 beat 吃进 $p$ 个打包点积，所以同尺寸下 FP4
的峰值是 FP8 的两倍。整除时 $\text{MACs}=A_{\text{row}}B_{\text{col}}I\cdot
V N_{PE}p$，利用率损失只来自尾 tile 与流水填充：

$$
\eta_{\text{map}}=\frac{\text{MACs}}{A_{\text{row}}B_{\text{col}}I\cdot V N_{PE}p}
$$

**片上流带宽**：一个 tile 要搬 $R_{\text{reuse}}\times K$ 的 A、
$K\times N_{PE}$ 的 B、各自的 `E8M0` 缩放字节（每 32 元素 1 字节）和结果；按
`--tcdm-bits` 折算成流周期。tile 的流周期超过它的计算周期时阵列挨饿，超出部分
记入 `stall cycles`。

**片外**：每个输出 tile 的 A/B 作为一次 DRAM 读、结果作为一次写，走与脉动阵列
相同的 Ramulator 后端，`--double-buffer` 决定读延迟是否与计算重叠。

## 三族差异

| | 脉动 | MX core | 广播外积 |
|---|---|---|---|
| 计算对象 | tile 内 $H\times W$ 个 $C$ 元素 | tile 内 $R_{\text{reuse}}\times N_{PE}$ 个 $C$ 元素 | tile 内 $R\times C$ 个 $C$ 元素 |
| 一拍退休 | 一行 demand（每端口 1 个元素） | 一个 beat：$V\cdot N_{PE}\cdot p$ MAC | 一次外积：$R\cdot C$ MAC |
| 归约维去哪 | `ws`/`is` 进阵列，`os` 在 fold 内流过 | 折成 beat（$I$ 个） | 完全摊进发射槽（$K$ 拍） |
| 每个 tile / fold 的填充 | $H+W-2$ 拍波前 | $R_{\text{pipe}}+O_{\text{tile}}$ 拍 | 无，只在结尾付一次 $R_{\text{pipe}}$ |
| 片上访存粒度 | 逐元素 → $L$ 字节行，命中 / 未命中 | 整 tile 字节 ÷ TCDM 带宽 | 整 tile 字节 ÷ DRAM |
| 额外代价 | bank 冲突、split-K 归约、布局转换 | tile 流超过计算周期时挨饿 | 无 |

三种模型的周期不能互相套用：脉动的 $T_{\text{compute}}$ 随 fold 数线性增长，且
每个 fold 重付一次波前；MX 的每 tile 代价是流水填充而不是波前；外积把整个 $K$
摊进发射槽后只留一个固定延迟。同一 GEMM 下三者的比值，本质上就是「每拍 MAC 数
× 填充占空比」的比值。

## 约束

`--vector-size` 必须是 `--block-size` 的整数倍（一个点积至少一个 MX block），
`npe` 与 block 大小必须互相整除（量化器按整块处理），TCDM 宽度与数据通路通道
宽必须是 8 的倍数。不整除的形状按上取整收取整 tile 的代价，浪费体现在
`mapping efficiency` 里。
