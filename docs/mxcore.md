# MX tensor core（`mxcore`）

> 本页讲 mxcore family：算什么、一拍做什么、算多少拍、性能怎么算。
> MX 格式与元素类型见[数据通路与混合精度](datapath.md)，三族对比见
> [三种架构总览](implementations.md)。

## 计算全景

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

元素格式与 block 大小不在这里：它们是 datapath 与 memory 的参数
（`--mx-format` / `--block-size` / `--no-quantize`），三族共用。MX 核只是按
`MemoryConfig::widths()` 给出的线宽决定一拍搬几个元素——这正是「格式与架构正交」：
同一份 fp4 数据，mxcore、脉动阵列与广播外积算出来的都是 4 bit + 每 block 一个缩放
字节。

## 组织方式：每拍做什么、做多少拍

一拍 = 一个 transport beat：$V$ 个激活和 $V\times N_{PE}$ 个权重流过，退休
$V\cdot N_{PE}\cdot p$ 次 MAC（$p$ 是打包因子，FP4 两个元素挤一条 8 bit 通道，
所以 $p=2$；FP6 按 1 元素 1 字节，$p=1$）。每个 tile 需要

$$
A_{\text{row}}=\left\lceil\frac{M}{R_{\text{reuse}}}\right\rceil,\quad
B_{\text{col}}=\left\lceil\frac{N}{N_{PE}}\right\rceil,\quad
I=\left\lceil\frac{K\cdot R_{\text{reuse}}}{V\cdot p}\right\rceil
$$

个 beat，外加弹性流水线的填充与每 tile 固定开销：

$$
T_{\text{compute}}=A_{\text{row}}B_{\text{col}}
\left(I+R_{\text{pipe}}+O_{\text{tile}}\right)-1
$$

`tile_overhead` 默认 0，需要吸收不建模的每 tile 代价时才设成正数；
`pipe_regs` 是每个 tile 都要重付一次的填充，这一点和脉动阵列的波前不同。

## 性能分析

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

## 约束

`--vector-size` 必须是 `--block-size` 的整数倍（一个点积至少一个 MX block），
`npe` 与 block 大小必须互相整除（量化器按整块处理），TCDM 宽度与数据通路通道
宽必须是 8 的倍数。不整除的形状按上取整收取整 tile 的代价，浪费体现在
`mapping efficiency` 里。

block 大小来自 memory 配置，因此这三条约束里前两条由 `SimConfig::validate` 在
分派到 mxcore 时检查：把 `--block-size` 改小（例如 `16`）可以让 `vector-size 16`
的模板通过校验，代价是缩放字节翻倍。
