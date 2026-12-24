# 脉动阵列（`systolic`）

> 本页讲 systolic family：算什么、一拍做什么、算多少拍、性能怎么算。
> 七种数据流（`ws` / `os` / `is` / `ws-os` / `as-os` / `rs` / `ws-is`）的阵列映射见
> [数据流与架构模板](dataflows.md)，三族对比见[三种架构总览](implementations.md)。

## 计算全景

一个 $H\times W$ 的 MAC 阵列负责 `C` 的一个 $H\times W$ 分块，每个 PE 只累加
自己那一个输出元素的一段归约：

$$
C_{ij}\mathrel{+}=\sum_{p=p_0}^{p_1-1}A_{ip}B_{pj},
\qquad (i,j)\in\text{一个 }H\times W\text{ tile}
$$

数据流决定“哪一维铺在拍上”：`ws` 把 $K$ 铺在行、$N$ 铺在列、让 $M$ 流过；
`os` 把 $M,N$ 铺在阵列、让 $K$ 流过；`is` 把 $K,M$ 铺在阵列、让 $N$ 流过。
七种数据流在底层复用这三套骨架，另外四种只是驻留策略不同（被驻留的操作数只从
DRAM 读一次），周期公式与对应骨架相同。

| dataflow | 阵列覆盖 | 流过 | fold 数 |
|---|---|---|---|
| `ws` | $K\times N$ | $M$ | $\lceil K/H\rceil\lceil N/W\rceil$ |
| `os` | $M\times N$ | $K$ | $\lceil M/H\rceil\lceil N/W\rceil$ |
| `is` | $K\times M$ | $N$ | $\lceil K/H\rceil\lceil M/W\rceil$ |

## 组织方式：每拍做什么、做多少拍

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

## 性能分析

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
行列块重复。这些项的记账细节见[设计](design.md)。
