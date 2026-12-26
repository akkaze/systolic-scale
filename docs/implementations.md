# 三种架构总览

> 本页是三种架构的入口与对比：分层、共同数学对象、参数归属、三族差异对照，以及
> 同一 GEMM 上的实测横向对比。每族的细节各占一页：[脉动阵列](systolic.md) ·
> [MX tensor core](mxcore.md) · [广播外积](outer.md)。

模拟器描述的是**一族矩阵乘法实现**，不是某一块阵列。实现由两层决定：外层是
**family（大实现）**，内层是这个 family 自己的**variant（小实现）**。把两层
分开，`as` / `ws` / `os` 才不会被拉平成和另一个引擎并列的名字。

```d2
direction: down

impl: "一个实现 = family（外层）+ variant（内层）" {
  style.fill: transparent
  style.stroke: "#94a3b8"

  systolic: "Systolic · 脉动阵列" {
    style.fill: transparent
    style.stroke: "#2dd4bf"
    array: "--height × --width、--clusters、--split"
    variant: "variant：--dataflow = ws / os / is / ws-os / ws-is / as-os / rs"
    array -> variant
  }

  mxcore: "MxCore · 微缩放 tensor core" {
    style.fill: transparent
    style.stroke: "#f472b6"
    array: "--vector-size × --npe、--reuse、--pipe-regs、--tcdm-bits"
    variant: "variant：v×npe 与 reuse 的任意组合"
    array -> variant
  }

  outer: "OuterProduct · 广播外积" {
    style.fill: transparent
    style.stroke: "#f59e0b"
    array: "--height × --width、--pipe-regs、--datapath"
    variant: "variant：任意非零 rows × cols，pipe = 0 即同拍结果"
    array -> variant
  }
}
```

`--dataflow` / `--clusters` 只对 `systolic` 生效，`--vector-size` 等只对
`mxcore` 生效；`--height` / `--width` 由 systolic 与 outer 共用，`--pipe-regs`
由 mxcore 与 outer 共用。用错 family 会直接报错，而不是被悄悄忽略。

**元素格式不在这个分层里**：`--mx-format` / `--block-size` / `--no-quantize`
描述的是操作数的元素格式与共享缩放，属于 datapath 与 memory，三族通用。MX 格式
不是第三族，脉动阵列和广播外积一样能跑 fp4；三族只是按
`MemoryConfig::widths()` 的线宽去算 cache line 占用与 DRAM 流量。细节见
[数据通路与混合精度](datapath.md)。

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
上，再把三个维度中的一个铺到时间（拍）上，剩下的维度送进阵列当数据流。三页细节
都用同一顺序展开：先写它真正计算的式子，再写每拍算什么、算多少拍，最后才是性能
与代价分析。

记号在三页里通用。脉动的 $H \times W$ 是阵列的行 × 列，外积的 $R \times C$ 是它的
`--height` / `--width`，MX 则用 $V$（点积深度）、$N_{PE}$（并行点积单元数）和
$R_{\text{reuse}}$（A 行复用深度）。$P_c$ 是脉动阵列的集群数，$b_A,b_W,b_C$ 是
激活、权重、累加器的位宽，$p$ 是 MX 的打包因子（同一通道装几个元素），$L$ 是一条
DRAM 事务的字节数（默认 64 B）。

## 三种架构

- [脉动阵列](systolic.md)：$H\times W$ 阵列，demand 矩阵逐拍驱动，`ws` / `os` /
  `is` 三套骨架加四种驻留变体。
- [MX tensor core](mxcore.md)：$V\times N_{PE}$ 点积阵列，tile 循环 + 每 32 元素
  共享一个 `E8M0` 指数。
- [广播外积](outer.md)：$R\times C$ 阵列，每拍一次秩 1 更新，累加器全在本地。

## 三族差异

把三页摆在一起，差别只有六个维度：每个实现算的是哪个对象、一拍退休多少、归约维
落在哪、换 tile 要付多少填充、访存按什么粒度记账、以及额外代价是什么。

<figure class="fig fig-wide">
  <img class="fig-light" src="../assets/arch-diff.svg" alt="三族差异对照：计算对象、一拍退休、归约维归属、填充、访存粒度与额外代价">
  <img class="fig-dark" src="../assets/arch-diff-dark.svg" alt="三族差异对照：计算对象、一拍退休、归约维归属、填充、访存粒度与额外代价">
</figure>
<figure class="fig fig-mobile">
  <img class="fig-light" src="../assets/arch-diff-narrow.svg" alt="三族差异对照（窄屏版）：每个 family 一张卡，卡内列出六个维度">
  <img class="fig-dark" src="../assets/arch-diff-narrow-dark.svg" alt="三族差异对照（窄屏版）：每个 family 一张卡，卡内列出六个维度">
</figure>

三种模型的周期不能互相套用：脉动的 $T_{\text{compute}}$ 随 fold 数线性增长，且
每个 fold 重付一次波前；MX 的每 tile 代价是流水填充而不是波前；外积把整个 $K$
摊进发射槽后只留一个固定延迟。同一 GEMM 下三者的比值，本质上就是「每拍 MAC 数
× 填充占空比」的比值。

## 同一 GEMM 上的横向对比

先固定可比条件：三族都取 **256 MAC/cycle** 的等面积配置，同一块 512 KiB 片上缓冲、
128 B/cycle、单通道 DDR4-2400。

- 脉动 $16\times16$，fp16；
- 外积 $16\times16$，fp16，同拍结果（`pipe=0`）；
- MX $32\times8$，fp8——它没有 fp16 模式，8 个并行点积单元只是把输出 tile 调窄，
  好让每拍 MAC 数与另两族对齐。

$1024\times1024\times1024$ 上的周期构成：

<figure class="fig">
  <img class="fig-light" src="../assets/arch-cycles.svg" alt="1024 立方 GEMM 上三族的 compute 与 stall：算力段几乎等长，差距全在等 DRAM 的 stall">
  <img class="fig-dark" src="../assets/arch-cycles-dark.svg" alt="1024 立方 GEMM 上三族的 compute 与 stall：算力段几乎等长，差距全在等 DRAM 的 stall">
</figure>

- **蓝色段几乎等长**：三族算出的 compute 周期相差不到 5%，说明「每拍 256 个 MAC」
  这一层是等价的，差距不来自算力。
- **差距全在橙色段**：外积的 stall 是 compute 的 5 倍，MX 是 3 倍，脉动 `ws` 是 2 倍，
  而 `ws-is` 只有 11%。
- **原因不是带宽而是复用**：外积每个 $16\times16$ 输出 tile 都要把 A、B 重读一遍，
  MX 每个 tile 重读 B，脉动 `ws` 的权重 tile 在 `M` 循环里被 LRU 反复淘汰；三者
  读的都是几百 MB，而 `ws-is` 因为两个算子都驻留，只读唯一数据（4 MB）。

同一组配置换三个形状，按同形状下脉动最优变体的吞吐归一化：

<figure class="fig">
  <img class="fig-light" src="../assets/arch-throughput.svg" alt="三种形状下三族的相对吞吐：方阵脉动领先，decode 三者都远离峰值且排序改变">
  <img class="fig-dark" src="../assets/arch-throughput-dark.svg" alt="三种形状下三族的相对吞吐：方阵脉动领先，decode 三者都远离峰值且排序改变">
</figure>

- **方阵上脉动领先且随规模变大**：$1024^3$ 时 529 GOPS，MX 149、外积 96；后两者的
  流量随 tile 数线性增长，规模翻倍并不改善，`ws-is` 的流量只随唯一数据量增长。
- **decode 形状把排序打乱**：`1\times2048\times2048` 下 `os` 骨架 12.2 GOPS 最快，
  外积 6.0，MX 2.3。三族都远离自己的峰值（连 `os` 也只有 2%）：GEMV 没有足够的输出行
  去摊薄权重读取，阵列再宽也填不满。
- **加宽是 MX 的解法，不是复用的解法**：把 MX 拉到 $32\times32$（1024 MAC/cycle）并换
  fp4（字节再减半），吞吐升到 918 GOPS 与 14.5 GOPS，都超过等面积脉动，但整体利用率
  仍只有 19% 与 0.3%——它是用 4～8 倍的阵列面积换回了吞吐。

### 小 K 与多段 GEMM：启动代价

方阵看的是稳态，逐层连发的 prefill、卷积或 decode 看的是启动。固定 $M=N=256$、
只扫 $K$，纵轴换成「实际 compute 周期 / 理想周期」，$1.0$ 即零开销：

<figure class="fig">
  <img class="fig-light" src="../assets/arch-smallk.svg" alt="小 K 下三族的启动开销：外积贴住理想下界，脉动的波前开销是常数项，MX 居中">
  <img class="fig-dark" src="../assets/arch-smallk-dark.svg" alt="小 K 下三族的启动开销：外积贴住理想下界，脉动的波前开销是常数项，MX 居中">
</figure>

- **外积贴着下界**：它没有填充与排空，$K$ 从 1 到 256 都正好
  $\lceil M/R\rceil\lceil N/C\rceil K$ 拍，compute 利用率恒为 100%。
- **脉动的开销是常数项**：$K \le H$ 时 fold 数由 $M$ 决定、不随 $K$ 变，但每个 fold
  仍要付 $2H+W-2$ 拍的波前，于是 $K=1$ 时是理想值的 19 倍；$K$ 涨到 64 以上才摊薄到
  1.2 倍。
- **MX 居中**：每个 tile 付一次流水填充 $R_{\text{pipe}}+O_{\text{tile}}$，$K=1$ 时
  3 倍，$K \ge 64$ 基本抹平。
- **买的是启动延迟，不是结果延迟**：累加链在两类阵列里都是 $K$ 次串行加法；外积省的是
  每次换 tile / 换层时重新注水排空的钱，层数越多、$K$ 越小，这笔钱累计得越多。反过来，
  单次大 GEMM 里它不值钱——$1024^3$ 上波前只占 77 k 拍里的 12 k。

所以选型的判据不是「哪族更快」，而是四个问题：这个形状有多少可复用的数据、缓冲
装不装得下、面积预算允许把阵列铺多宽、以及单位时间里要切换多少次 GEMM。

## 通用约束

脉动的约束在[数据流与架构模板](dataflows.md)，MX 的约束（vector-size 与 block
的整除关系等）在 [MX tensor core](mxcore.md) 页末；外积只要求两个维度非零。
