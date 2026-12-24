# 多通道并行与张量布局

> 本页只讲**片外**：DRAM 通道数、交错粒度与张量在 DRAM 里的落位。片上的 bank、
> 集群与布局见[片上并行与张量布局](onchip-parallelism.md)。

这一页讲片外这一侧的两个旋钮：**DRAM 控制器数量（通道数）** 与 **地址生成器（张量布局）**。
前面是旋钮、命令和该看哪几个指标，带宽账、交错粒度与实测分析集中在页尾。

## 1 怎么用：旋钮与报告指标

| 旋钮 | 取值 | 打开后模型会多算什么 |
|------|------|----------------------|
| `--dram-channels` | 正整数，必须是 2 的幂；`0`（默认）沿用 YAML 里的 `controllers` 列表 | 复制 `controllers` 列表，即 $N_{ch}$ 个通道；它决定 `ch = ⌊a/K⌋ mod N_ch` 里的模数，聚合带宽变成 $B_{agg}=N_{ch}B_{ch}$ |
| `--dram-interleave-bits` | 整数（YAML 里是 `channel_mapper.interleave_bits`，默认 0） | 交错粒度 $i$：每通道连续块 $K=B_{tx}2^{i}$ 字节，同一通道的访问步长随之变成 $K N_{ch}$ |
| `--layout` | `contiguous`（别名 `seq` / `serial` / `row-major`）、`channel[:tau]`、`token[:tau]`、`skewed[:tau]`，默认 `contiguous` | 换地址生成器 $a(r,c)$，也就是决定同一拍的元素落在哪些 SRAM 行和哪些 DRAM 通道上；非 `contiguous` 另计一次入口重排 |

裸写分块名（`--layout channel`）时 $\tau$ 逐操作数派生 $\tau_x=W_b/b_x$（$W_b$ 为 `--sram-bank-width`），
保证 tile 填满一个 bank 字；写 `channel:8` 这样显式固定用于对照实验，`:0` 会被 CLI 直接拒绝。
`--dram-channels` / `--dram-interleave-bits` 与 `--layout` 是两件事：前者决定 `ch = ⌊a/K⌋ mod N_ch`
里的 $K$ 与 $N_{ch}$，后者决定 $a$。

一条可以直接复制的命令：

```bash
tensorcore gemm --m 128 --n 2048 --k 2048 --height 32 --width 32 \
  --dram-channels 16 --sram-banks 8 --sram-bank-width 16 --layout skewed
```

报告里只盯四个数：

| 指标 | 它验证什么 |
|------|------------|
| `stall_cycles` | 访存反压。加通道、缩小交错粒度后它应当显著下降；所有共享同一条片外带宽的集群也都会体现在这一列 |
| `channel read spread` | 各通道读字节数的最小..最大值（`… .. … B over N channels`）。**总量均匀 ≠ 时间并行**：即使显示每个通道读得一样多，也可能因为同一拍全压在一个通道上而变慢 |
| `layout_conversion_bytes` / `layout_conversion_cycles` | 布局的入口重排有没有被计费：应等于 $2\times$ 各操作数字节数，`contiguous` 时为 0 |
| `sram_bank_conflict_cycles` | 布局是否真的改变了逐拍访问：换 `--layout` 时它应当随访问模式变化（报告里打印为 `SRAM bank cycles` 那一行的 conflicted cycles） |

判断依据始终是冲突周期和总周期，而不是单看 spread。

## 2 模型：元素 → 地址 → 通道

两个环节决定了元素落在哪个通道：

```d2
direction: down

elem: "元素 id e\n（Operands::gemm 稠密编号）"
line: "行号\nL(e) = ⌊e·b_e / B_tx⌋"
burst: "一次 burst\n连续 L 条\n（engine::alloc 顺序分配）"
ch: "通道\nch = ⌊a / K⌋ mod N_ch"
dram: "通道内地址\na′ = ⌊a /(K·N_ch)⌋·K + (a mod K)"

elem -> line -> burst -> ch -> dram
```

- **元素 → 行**：`Operands::gemm` 给每个操作数一个稠密 id，`touch()` 用
  $L(e)=\lfloor e\,b_e/B_{tx}\rfloor$ 折算成行号，$b_e$ 是该操作数的元素位宽（由
  datapath 决定），一条行就是一个 DRAM 事务。
- **行 → 物理地址**：`engine` 用 bump allocator 顺序分配，每次 miss 拿到一段**连续**
  的地址区间，长度正好是缺失行数 × $B_{tx}$。
- **地址 → 通道**：`CacheLineInterleave` 按 $K$ 字节切片做轮转，$K=B_{tx}2^{i}$，
  $i$ 就是 YAML 里的 `interleave_bits`；通道内地址把通道位从中间挖掉再拼回去。

一次事务的字节数由 DRAM 标准决定：

$$
B_{tx} = \frac{S_{pf}\, W_{ch}}{8} = \frac{8 \times 64}{8} = 64\ \text{B}
$$

DDR4 的预取长度 $S_{pf}=8$、通道位宽 $W_{ch}=64$ bit，所以一个事务正好 64 B——和
缓存行对齐，一个事务不会跨通道，这让「行」和「通道」的关系非常干净。

把这条映射摊开来看：连续的 $K$ 字节整段留在同一个通道里，下一段 $K$ 字节换到下一个通道，
走满 $N_{ch}$ 段后回到第一个通道。所以每个通道拿到的是「每 $K N_{ch}$ 字节出现一段 $K$ 字节」
的规则图案，$K$ 既是块长也是轮转周期。

```d2
direction: down

grid: "连续地址按 K 切片（K = B_tx·2^i），块与通道按顺序轮转对应" {
  grid-rows: 2
  grid-columns: 5
  b0: "[0, K)"
  b1: "[K, 2K)"
  b2: "[2K, 3K)"
  b3: "[3K, 4K)"
  b4: "…"
  c0: "ch 0"
  c1: "ch 1"
  c2: "ch 2"
  c3: "ch 3"
  c4: "回到 ch 0"
}
note: "ch = ⌊a/K⌋ mod N_ch：每过 K 字节换下一个通道（--dram-interleave-bits）" {
  style.fill: transparent
}
small: "K 小（i=0，K = B_tx）：同通道连续块短，很快轮转到下一个通道" {
  style.fill: transparent
}
big: "K 大（i↑，K = B_tx·2^i）：同通道连续块变长，同通道步长 K·N_ch" {
  style.fill: transparent
}

grid -> note
note -> small: "K 减小"
note -> big: "K 增大"
```

也就是说 $K$ 决定的是「一段连续访问能在同一通道里待多长」：$K$ 小则轮转快，一拍更容易摊到
多个通道上；$K=B_{tx}2^{i}$ 变大时同一通道的连续块变长、同通道步长 $KN_{ch}$ 也随之变大，
一旦超过一个 DRAM row 就退化成第 6 节那组实测。

## 3 张量布局：三种分块地址生成

布局不是图级的统一标准，而是**某个脉动实现的地址生成器**：列组广播、行组广播、对角波前
需要的连续向量不同，所以 `--layout` 直接选一种，而不是追求全图统一。

记元素在线性行主序里的编号 $e=rN+c$（$r$ 为 token 行，$c$ 为通道/列），元素宽度 $b$ 字节，
分块宽度 $\tau$ 由 SRAM bank 字宽派生（$\tau b=W_b$）。四种地址函数是：

**`contiguous`（默认）**：不做重排，通道完全由第 2 节的交错决定。

$$
a(r,c)=a_0+(rN+c)\,b
$$

**`channel`**：$[c/\tau,\ \ell,\ \tau]$。同一 token 的 $\tau$ 个相邻通道连续存放，
一个连续向量正好喂一个 PE 列组。

$$
a(r,c)=a_0+\big(\lfloor c/\tau\rfloor M+r\big)\,\tau b+(c\bmod\tau)\,b
$$

**`token`**：$[\ell/\tau,\ c,\ \tau]$。同一通道的 $\tau$ 个相邻 token 连续存放，
对应按行组广播的实现。

$$
a(r,c)=a_0+\big(\lfloor r/\tau\rfloor N+c\big)\,\tau b+(r\bmod\tau)\,b
$$

**`skewed`**：在 `channel` 基础上，把第 $g=\lfloor c/\tau\rfloor$ 个通道组整体的 token
相位旋转 $g$，让对角波前在每一拍读到不同组的同一相位，且不额外增加容量。

$$
a(r,c)=a_0+\Big(gM+\big((r+g)\bmod M\big)\Big)\,\tau b+(c\bmod\tau)\,b,
\qquad g=\lfloor c/\tau\rfloor
$$

三种分块都把被分的那一维补齐到 $\tau$ 的倍数（padding 计入容量、不参与计算），
所以元素到地址是**一一映射**，不会有两个元素抢同一地址。

**通道仍然由地址低位决定**，与第 2 节完全一致：

$$
\mathrm{ch}=\left\lfloor \frac{a}{K}\right\rfloor \bmod N_{ch}
$$

也就是说，布局并没有换掉「地址 → 通道」的规则，它换的是**哪些元素在同一拍被访问、因而
同时压在哪些通道上**。这就是为什么布局的收益必须体现在冲突周期和 DRAM 调度上，而不是
体现在总流量上。

以一个 4×4 矩阵、$\tau=2$ 为例（行 = token $r$、列 = 通道 $c$），格内数字是重排后的线性
地址下标 $\mathrm{permuted\ id}$，可以直接看出三种分块把哪些元素挤到了相邻地址：

```d2
direction: down

legend: "4×4 矩阵，行 = token r，列 = channel c，τ = 2\n格内数字 = 重排后的线性地址"
contig: "contiguous：e = r·4 + c" {
  grid-rows: 4
  grid-columns: 4
  c00: "0"
  c01: "1"
  c02: "2"
  c03: "3"
  c10: "4"
  c11: "5"
  c12: "6"
  c13: "7"
  c20: "8"
  c21: "9"
  c22: "10"
  c23: "11"
  c30: "12"
  c31: "13"
  c32: "14"
  c33: "15"
}
chan: "channel：(⌊c/τ⌋·4 + r)·τ + c%τ" {
  grid-rows: 4
  grid-columns: 4
  c00: "0"
  c01: "1"
  c02: "8"
  c03: "9"
  c10: "2"
  c11: "3"
  c12: "10"
  c13: "11"
  c20: "4"
  c21: "5"
  c22: "12"
  c23: "13"
  c30: "6"
  c31: "7"
  c32: "14"
  c33: "15"
}
tok: "token：(⌊r/τ⌋·4 + c)·τ + r%τ" {
  grid-rows: 4
  grid-columns: 4
  c00: "0"
  c01: "2"
  c02: "4"
  c03: "6"
  c10: "1"
  c11: "3"
  c12: "5"
  c13: "7"
  c20: "8"
  c21: "10"
  c22: "12"
  c23: "14"
  c30: "9"
  c31: "11"
  c32: "13"
  c33: "15"
}
skew: "skewed：组 g=⌊c/τ⌋ 的 token 相位 +g" {
  grid-rows: 4
  grid-columns: 4
  c00: "0"
  c01: "1"
  c02: "10"
  c03: "11"
  c10: "2"
  c11: "3"
  c12: "12"
  c13: "13"
  c20: "4"
  c21: "5"
  c22: "14"
  c23: "15"
  c30: "6"
  c31: "7"
  c32: "8"
  c33: "9"
}

contig -> chan: "按通道分块"
chan -> tok: "换分块维度"
tok -> skew: "组 g 相位 +g"
```

三种分块与 `contiguous` 的差别不在通道公式（都还是 $\lfloor a/K\rfloor \bmod N_{ch}$），
而在**同一拍落到哪些地址**。要判断某个实现该用哪种，先看它的 PE 是按列组读、按行组读，
还是按对角波前读；再看 $\tau b$ 是否等于 bank 字宽 $W_b$（粒度条件见第 6 节）。

分块布局的代价是**入口一次重排**：从 `contiguous` 换到任何分块布局都要读一遍、写一遍，
即 $2\times$ 张量字节数，单独记在 `layout_conversion_bytes` / `layout_conversion_cycles`；
相邻算子若接受同一布局，中间张量保持不动，否则每个不兼容边界再付一次。实测数值见
[片上并行与张量布局](onchip-parallelism.md) 里同一配置下 `channel` / `token` / `skewed`
的冲突周期对比。

## 4 布局的实现

配置层只有一枚字段，`MemoryConfig::layout`，枚举就是三种分块加一个不重排：

```rust
pub enum TensorLayout {
    Contiguous,
    ChannelBlocked { tau: usize },
    TokenBlocked { tau: usize },
    Skewed { tau: usize },
}
```

`tau` 有三种来源（`TensorLayout::tau_for`）：

- `Contiguous` 恒为 1，地址就是 `id`；
- 裸写 `channel` / `token` / `skewed` 时 `tau = 0`，按操作数位宽派生
  $\tau_x = W_b / b_x$（$W_b$ 为 `--sram-bank-width`），保证 tile 填满一个 bank 字；
  混合精度下各操作数 $\tau$ 不同：16 B 字宽下 fp16 是 8、int4 是 32、fp32 是 4；
- `:<tau>` 显式固定，用于对照实验；`:0` 会被 CLI 直接拒绝。

地址计算在 `sim/memory/layout.rs::permuted_id`，引擎在每次触发行时把元素 id 映射成
张量内偏移（`engine::touch` / `ofmap_line`），所以同一元素永远得到同一地址，跨 burst 的
行局部性不再失真。`requires_conversion()` 决定是否计一次入口重排：除 `contiguous`
外都记 `2×` 张量字节数。

## 5 通道数的收益：带宽账与饱和点

单通道的可持续带宽可以实测反推：把 1 通道的 stall 全算作访存时间，

$$
B_{ch} = \frac{Q}{T_{stall}(1)} = \frac{84.93\ \text{MB}}{6.243\times10^{6}} = 13.6\ \text{B/tCK}
\;\approx\; 16.3\ \text{GB/s}
$$

（$t_{CK}\approx0.833$ ns；DDR4-2400 x64 的引脚上限是 19.2 GB/s，模型里剩下的是
行激活/命令间隔开销。）

于是总时间有一个 roofline 下界：

$$
T_{total} \;\ge\; \max\left(T_{cmp},\ \frac{Q}{N_{ch}B_{ch}}\right),
\qquad Q = Q_{read} + Q_{write}
$$

令 $\mu=T_{stall}(1)/T_{cmp}=6.87$，速度上限与所需通道数分别是

$$
S(N_{ch}) \;\le\; 1+\mu = 7.87,
\qquad
N^{*} = \left\lceil \frac{Q}{B_{ch}\,T_{cmp}} \right\rceil = \left\lceil 6.87 \right\rceil = 7 \;\rightarrow\; 8
$$

实测 8 通道 7.45×（上界 7.87×），16 通道 7.75×，与「$N^{*}$ 取 2 的幂」完全吻合。
$N^{*}$ 还有个更直观的形式——用它和算术强度挂钩：

$$
I = \frac{2MNK}{Q} = 12.6\ \text{FLOP/B},
\qquad
\beta = \frac{1}{I} = 0.079\ \text{B/FLOP}
$$

$$
N^{*} = \left\lceil \frac{P_{eff}\,\beta}{B_{ch}} \right\rceil
$$

- 峰值阵列 $P=1024$ MAC/cycle（2048 FLOP/cycle）需要 $2048\times0.079=162$ B/cycle，
  即 **12 个通道**；
- 但该工作负载的计算利用率只有 50.6%，实际只有 590 MAC/cycle $\Rightarrow$ 94 B/cycle
  $\Rightarrow$ **7 个通道**，取 8。

这解释了一个反直觉的现象：**阵列利用率越低，需要的通道越少**。想同时吃满阵列和带宽，
必须先把 tiling 做满（提高 compute utilization），再按上面的公式加通道，否则只会把
通道堆在一条已经饱和不到一半的计算流水线后面。

如果你更习惯用「访存时间 / 计算时间」这个比值，它等价于 $\mu$ 被通道数摊薄：

$$
\Pi = \frac{Q/(N_{ch}B_{ch})}{T_{cmp}} = \frac{\mu}{N_{ch}}
\begin{cases}
\Pi > 1 & \text{访存受限（加通道有收益）}\\
\Pi < 1 & \text{计算受限（加通道无收益）}
\end{cases}
$$

8 通道时 $\Pi = 6.87/8 = 0.86$，16 通道时 0.43——后者已经明显计算受限，实测也确实
只剩 4% 收益。

## 6 交错粒度：$K$ 必须小于一个 DRAM row

同一个 8 通道配置，只改 `interleave_bits`：

| `interleave_bits` | 每通道连续块 $K$ | 同通道步长 $K N_{ch}$ | stall 周期 | 总周期 |
|-------------------|------------------|------------------------|------------|--------|
| 0 | 64 B    | 512 B   | 50 580    | 959 891   |
| 3 | 512 B   | 4 KiB   | 54 237    | 963 548   |
| 6 | 4 KiB   | 32 KiB  | 3 584 836 | 4 494 147 |
| 9 | 32 KiB  | 256 KiB | 6 085 528 | 6 994 839 |
| 12 | 256 KiB | 2 MiB  | 6 227 157 | 7 136 468 |

拐点出现在 4 KiB～32 KiB 之间，正好是这个配置的 **row 大小**：

$$
R_{row} = N_{col} \times W_{ch}/8 = 1024 \times 8\ \text{B} = 8\ \text{KiB}
$$

条件是「同一通道的两次访问还落在同一个 row 里」：

$$
K\,N_{ch} \le R_{row}
\;\Longrightarrow\;
i \le \log_2\frac{R_{row}}{B_{tx}N_{ch}} = \log_2\frac{8192}{512} = 4
$$

$i=0$ 和 $i=3$ 满足条件（512 B / 4 KiB），$i=6$ 起步长 32 KiB 已经是 row 的 4 倍，
每次访问都开新行，实测退化 4.7×；$i=9$ 之后一次 burst 几乎整段压在一个通道上，等于
把多通道退回单通道。

> 这条约束是布局设计的硬边界：**任何「把张量按通道切块」的布局，块大小都不能超过
> $R_{row}$，否则通道并行度拿到的收益会被行缺失全部吃掉。**

## 7 实测汇总

固定工作负载（GEMM 128×2048×2048、32×32 阵列、`ws`、fp32、256 KiB SRAM、双缓冲），
只改 DRAM 配置里的控制器数量：

| 通道数 | 计算周期 | stall 周期 | 总周期 | 相对 1 通道 | 吞吐 |
|--------|----------|------------|--------|-------------|------|
| 1  | 909 311 | 6 243 038 | 7 152 349 | 1.00× | 180.2 GOPS |
| 2  | 909 311 | 2 666 771 | 3 576 082 | 2.00× | 360.5 GOPS |
| 4  | 909 311 | 881 577   | 1 790 888 | 3.99× | 719.8 GOPS |
| 8  | 909 311 | 50 580    | 959 891   | 7.45× | 1 342.9 GOPS |
| 16 | 909 311 | 14 271    | 923 582   | 7.75× | 1 395.7 GOPS |

三条可以直接用的结论：

1. **通道数是唯一近似线性的杠杆**：1 → 8 通道把 stall 从 6.24 M 压到 50.6 k，总周期
   缩短 7.45×，此后撞上计算墙（计算周期固定 909 311），16 通道只再多 4%。
2. **交错粒度必须细**：把 `interleave_bits` 从 0 提到 6（每通道 4 KiB 连续块）就会让
   8 通道退化到 4.49 M 周期，提到 9 就几乎退回单通道水平（6.99 M）。原因是每通道的
   访问步长超过了 DRAM 的一个 row。
3. **布局是脉动实现的一部分，不是全局旋钮**：`--layout` 选的是地址生成器
   （`contiguous` / `channel` / `token` / `skewed`），它决定同一拍的访问落在哪些
   SRAM 行与 DRAM 通道上，分块宽度由 bank 字宽派生（$\tau b=W_b$）。三种分块布局的
   差别远小于通道数和交错粒度（第 3 节）。

按上面的账，选型顺序是：

1. 先按第 5 节的 $N^{*}=\lceil P_{eff}\beta/B_{ch}\rceil$ 定通道数，取 2 的幂；
2. 再按第 6 节的 $K N_{ch}\le R_{row}$ 定交错粒度；
3. 最后才按第 3 节选地址生成器：它决定同一拍压哪些通道，量级差异小于前两步。

## 8 复现

```bash
# 1 通道基线
tensorcore gemm --m 128 --n 2048 --k 2048 --height 32 --width 32 \
  --dram configs/ddr4_2400.yaml

# 8 通道：--dram-channels 自动复制 controllers 列表，其余不变
tensorcore gemm --m 128 --n 2048 --k 2048 --height 32 --width 32 \
  --dram configs/ddr4_2400.yaml --dram-channels 8

# 交错粒度扫描：0 / 3 / 6 / 9 / 12
tensorcore gemm --m 128 --n 2048 --k 2048 --height 32 --width 32 \
  --dram-channels 8 --dram-interleave-bits 6

# 地址生成器对比：contiguous / channel / token / skewed（裸写时 τ 逐操作数派生）
tensorcore gemm --m 128 --n 2048 --k 2048 --height 32 --width 32 \
  --dram-channels 16 --sram-banks 8 --sram-bank-width 16 --layout skewed
```

`controllers` 数量必须与 `CacheLineInterleave` 要求的 2 的幂一致（CLI 会直接拒绝非 2 的幂），
且每个控制器的 `dram.count` 里第一维就是通道数，复制列表即等价于复制通道。

## 9 局限

- **不建模数据总线占用**：Ramulator 只约束命令间隔（tCCD/tRRD/tFAW 等），不占用 data
  bus，所以单通道可持续带宽 13.6 B/tCK 反而低于 19.2 GB/s 的引脚上限；绝对 GOPS 偏
  乐观，但**通道之间的相对扩展性不受影响**。
- **`bandwidth util.` 是名义值**：报告里的分母是配置中的 `bytes_per_cycle`（默认 64
  B/cycle，对应 8 通道）。单通道配置该列需要除以 8 才是真实占用率，8 通道时 >100% 是
  因为分子按「事务字节数 / 总周期」算，而总周期里计算与访存是重叠的。
- **DRAM 侧仍是批量连续搬运**：布局重排的是元素在张量内的偏移，作用在 SRAM 行号和逐拍
  地址上；一次 tile 的片外读仍按 bump allocator 给的连续区间下发，所以布局改变的是
  `sram_bank_conflict_cycles`，不是每个 DRAM 事务落在哪个通道。跨 burst 的行命中率同样
  没有建模（bump allocator 不复用地址）。
- 以上数字都是 `release` 构建、单线程、`sram_kb=256`、`ws` 数据流、`double_buffer`
  开启的结果；关掉双缓冲后同一 8 通道配置的总周期是 17 055 664（180.6 GOPS），
  即双缓冲本身带来 17.8× 的差别，**它比通道数更重要，不能和通道实验混着谈**。
