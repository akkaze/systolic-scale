# 广播外积（`outer`）

> 本页讲 outer family：算什么、一拍做什么、算多少拍、性能怎么算。
> 三族对比见[三种架构总览](implementations.md)，与脉动阵列共用的访存后端见
> [设计](design.md)。

## 计算全景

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

## 组织方式：每拍做什么、做多少拍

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

## 性能分析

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

访存侧按输出 tile 记字节：一个 tile 读 $R\times K$ 的 A、$K\times C$ 的 B、写
$R\times C$ 的结果，作为一次 DRAM 读和一次写交给与脉动阵列相同的 Ramulator
后端，`--double-buffer` 决定读延迟是否与计算重叠。
