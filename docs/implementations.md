# 实现分层与阵列模型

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

## 广播式外积（`--impl outer`）

每拍把 $R$ 个激活和 $C$ 个权重分别沿行、列广播到 $R\times C$ 个 PE；PE $(i,j)$
直接计算 $a_i b_j$ 并更新自己的输出累加器。数据不沿 PE 链传播，所以没有脉动阵列
的波前注水/排空，也不需要 PE 间重定时链。默认 32×32 只是模板值，`--height` 与
`--width` 可以独立覆盖。

这是**行/列内的空间复用**：32×32 阵列下，每拍 1 份激活同拍供该行 32 个 MAC
使用，1 份权重同拍供该列 32 个 MAC 使用。扇出等于另一维，即激活为 $C$、权重为
$R$，$R=C=32$ 时才恰好都是 32；它是同一拍内的广播复用，不是跨拍保留操作数的
时间复用。

| 参数 | 含义 |
|------|------|
| `rows = --height` | 输出 tile 行数；每个激活广播到 `cols` 个 PE |
| `cols = --width` | 输出 tile 列数；每个权重广播到 `rows` 个 PE |
| `pipe_regs = --pipe-regs` | 固定 MAC 结果延迟；0 是理想的同拍结果 |
| `--datapath` | 激活、权重、累加器位宽，同时决定源总线位宽和 DRAM 流量 |

总发射槽数和最终结果的 0 基周期下标为

$$
T_{\text{issue}}=\left\lceil\frac{M}{R}\right\rceil
\left\lceil\frac{N}{C}\right\rceil K,\qquad
T_{\text{compute}}=T_{\text{issue}}-1+R_{\text{pipe}}
$$

所有 tile 可以连续发射，$R_{\text{pipe}}$ 只在最后一次发射后支付一次，不乘 tile
数。峰值是每拍 $R C$ 次 MAC；尾 tile 的浪费进入 `mapping efficiency`，固定延迟进入
`compute utilization`。统计中的 `outer` 还给出 A/B 扇出和源侧总线宽度
$R b_A$、$C b_B$。

```bash
# 理想 32x32 int8 外积，同拍结果
tensorcore gemm --impl outer --datapath int8 --m 128 --n 128 --k 128

# 参数化 16x64 阵列，7 拍固定 MAC 延迟
tensorcore gemm --preset outer-32x32 --height 16 --width 64 --pipe-regs 7 \
    --m 32 --n 128 --k 8 --json
```

### 模型边界

`outer` 建的是「广播外积 + 本地累加」这一类结构（Google Coral NPU 的 Zvt 单元
即属此类）：每拍把一对向量乘进本地累加器，操作数不沿 PE 链传递。模型假设发射
initiation interval 为 1、每个在途上下文都有独立累加状态，不复刻具体指令、
多线程端口和 RAW 冒险；`pipe_regs=0` 是理想同拍结果，`pipe_regs=n` 才是流水线
真实延迟。

物理上，A 的扇出是 $C$、B 的扇出是 $R$，行总线与列总线可以走正交金属层，交叉点
分层避让，不需要级间重定时链；代价是长距离广播、时钟树、布线功耗，以及 $N$ 增大
后的阵列边缘出线压力。这些属于实现代价，模型只记录结构，不编造功耗数值。

## MXCore 模型

MXCore 是挂在 TCDM 上的 HWPE 微缩放矩阵乘法加速器：软件写寄存器描述 GEMM，
硬件按固定循环嵌套把 tile 流过片上输出缓冲，FP32 累加，可选在出口把结果重新
量化成 MXFP8。

| 参数 | 含义 |
|------|------|
| `vector_size` | 一次点积的元素个数，等于一个 MX block |
| `npe` | 并行点积单元数，等于输出 tile 列宽 |
| `reuse` | A 行复用因子，等于输出缓冲槽位数 |
| `pipe_regs` | 弹性流水线输入级数，构成每个 tile 的填充代价 |
| `src` / `block_size` | 元素格式与共享指数块大小，一起决定流宽度 |
| `quantize` | 出口是否把 FP32 结果量化回 MX 格式 |

**循环嵌套**（MXCore 的寄存器语义）：

$$
A_{\text{row}}=\left\lceil \frac{M}{R} \right\rceil,\quad
B_{\text{col}}=\left\lceil \frac{N}{NPE} \right\rceil,\quad
\text{IterCount}=\left\lceil \frac{K\cdot R}{V\!\cdot\!p} \right\rceil
$$

其中 $p$ 是打包因子：元素窄于数据通路通道（`src_width`=8 bit）时装进同一条
通道，`FP4` 因此 $p=2$；`FP6` 不能整除通道宽，按 1 个元素 1 字节计，$p=1$。

$$
t_{\text{compute}}=\sum_{\text{tiles}}\left(\text{IterCount}+R_{\text{pipe}}+O_{\text{tile}}\right)-1
$$

$O_{\text{tile}}$（`tile_overhead`）是每个 tile 的可选固定开销，默认 0；需要吸收
不建模的每 tile 代价时才设成正数。

每个 beat 退休 $V\cdot NPE\cdot p$ 次乘加，所以整除时
$\text{MACs}=A_{\text{row}}B_{\text{col}}\text{IterCount}\cdot V NPE\,p$，利用率
不到 100% 的部分只来自流水线填充和不满的尾 tile。

**片上流带宽**：一个输出 tile 要搬 $R\times K$ 的 A、$K\times NPE$ 的 B、
各自的 E8M0 缩放字节，以及结果；按 `--tcdm-bits` 折算成流周期。tile 的流周期
超过它的计算周期时，阵列挨饿，超出部分记入 `stall cycles`。

**片外**：每个输出 tile 的 A/B 作为一次 DRAM 读、结果作为一次写，走与脉动
阵列相同的 Ramulator 后端，`--double-buffer` 决定读延迟是否与计算重叠。

## 三族的计算方式对比

三族共用同一套记账。一次仿真报告的总周期是

$$
T_{\text{total}}=T_{\text{compute}}+T_{\text{stall}}+T_{\text{sram}}
+T_{\text{reduce}}+T_{\text{layout}}
$$

$T_{\text{compute}}$ 由阵列自身的时序决定；$T_{\text{stall}}$ 是片外等待，
$T_{\text{sram}}$ 是片上 bank 冲突拉长的拍数，$T_{\text{reduce}}$ 是 split-K
归约，$T_{\text{layout}}$ 是布局重排的一次性搬运。三族的差别集中在第一项和
访存粒度上。

记 GEMM 为 $C[M,N]=A[M,K]\cdot B[K,N]$，$b_A,b_W,b_C$ 为激活 / 权重 / 累加器
位宽，$L$ 为一条 DRAM 事务的字节数（默认 64 B）。

### 脉动阵列

`ws` 用 $H\times W$ 覆盖 $K\times N$，`os` 覆盖 $M\times N$，`is` 覆盖
$K\times M$，fold 数由被覆盖的两维决定：

$$
F_{\text{ws}}=\left\lceil\frac{K}{H}\right\rceil\left\lceil\frac{N}{W}\right\rceil,\qquad
F_{\text{os}}=\left\lceil\frac{M}{H}\right\rceil\left\lceil\frac{N}{W}\right\rceil,\qquad
F_{\text{is}}=\left\lceil\frac{K}{H}\right\rceil\left\lceil\frac{M}{W}\right\rceil
$$

补零与 skew 之后三张 demand 矩阵等长，每行恰好一拍；满 fold 的行数是

$$
R_{\text{ws}}=M+2H+W-2,\qquad
R_{\text{os}}=K+H+W-2,\qquad
R_{\text{is}}=N+2H+W-2
$$

$$
T_{\text{compute}}=\sum_{f=1}^{F}R_f-1
$$

其中的 $H+W-2$ 是波前注水与排空：`ws` / `is` 先把固定操作数装满阵列再流入另一
维，所以多付一份 $H$；`os` 两个操作数同拍流入。峰值是 $H\cdot W\cdot P_c$
（$P_c$ 为集群数），映射效率按 fold 平均为
$\frac{1}{F}\sum_f \text{MAC}_f/(HW)$。

### MX tensor core

$$
A_{\text{row}}=\left\lceil\frac{M}{R}\right\rceil,\quad
B_{\text{col}}=\left\lceil\frac{N}{NPE}\right\rceil,\quad
I=\left\lceil\frac{K\cdot R}{V\cdot p}\right\rceil
$$

$$
T_{\text{compute}}=A_{\text{row}}B_{\text{col}}
\left(I+R_{\text{pipe}}+O_{\text{tile}}\right)-1
$$

峰值是 $V\cdot NPE\cdot p$：一个 beat 吃进 $p$ 个打包点积，所以 FP4 的峰值是同
尺寸 FP8 的两倍。映射效率为
$\text{MACs}/\left(A_{\text{row}}B_{\text{col}}I\,V NPE\,p\right)$，不满的部分只
来自尾 tile 与流水填充。

### 广播外积

$$
T_{\text{compute}}=\left\lceil\frac{M}{R}\right\rceil
\left\lceil\frac{N}{C}\right\rceil K-1+R_{\text{pipe}}
$$

峰值是 $R\cdot C$。$K$ 已经在发射槽里逐拍走完，因此填充只有最后一次发射之后的
$R_{\text{pipe}}$，不按 tile 重复。

### 差异从哪来

| | 脉动 | MX core | 广播外积 |
|---|---|---|---|
| 一拍退休 | 一行 demand（每端口 1 个元素） | 一个 beat：$V\cdot NPE\cdot p$ MAC | 一次外积：$R\cdot C$ MAC |
| 每个 tile / fold 的填充 | $H+W-2$ 拍波前 | $R_{\text{pipe}}+O_{\text{tile}}$ 拍 | 无，只在结尾付一次 $R_{\text{pipe}}$ |
| 折叠方式 | 折叠两维，第三维在 fold 内流过 | $M/R\times N/NPE$ 个 tile，$K$ 折成 beat | 输出 tile 固定，$K$ 逐拍累加 |
| 片上访存粒度 | 逐元素 → 64 B 行，命中 / 未命中 | 整 tile 字节 ÷ TCDM 带宽 | 整 tile 字节 ÷ DRAM |
| 额外代价 | bank 冲突、split-K 归约、布局转换 | tile 流超过计算周期时挨饿 | 无 |

三种模型的周期不能互相套用：脉动的 $T_{\text{compute}}$ 随 fold 数线性增长，且
每个 fold 重付一次波前；MX 的每 tile 代价是流水填充而不是波前；外积把整个 $K$
摊进发射槽后只留一个固定延迟。同一 GEMM 下三者的比值，本质上就是「每拍 MAC 数
× 填充占空比」的比值。

### 访存账的区别

外积与 MX 都按 tile 记字节：一个输出 tile 读 $R\times K$ 的 A、$K\times NPE$ 的
B、写 $R\times NPE$ 的结果，MX 另加每 32 元素一个 E8M0 字节；除以 `--tcdm-bits`
得 MX 的流周期，超出该 tile 计算周期的部分进 `stall cycles`。

脉动阵列没有 tile 级字节预算：它把每个 demand 元素映射成地址，按 $L$ 字节的
cache line 查片上缓冲，命中不计，未命中才发一条 DRAM 读。因此它的片外流量由
数据流复用与张量布局决定，而不是一条固定公式——pin 住的算子只取一次，其余按
行列块重复。

## 约束

`--vector-size` 必须是 `--block-size` 的整数倍（一个点积至少一个 MX block），
`npe` 与 block 大小必须互相整除（量化器按整块处理），TCDM 宽度与数据通路通道
宽必须是 8 的倍数。不整除的形状按上取整收取整 tile 的代价，浪费体现在
`mapping efficiency` 里。
