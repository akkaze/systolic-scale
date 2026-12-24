# 结果

> 本页是实测曲线，复现命令在页尾；模型公式见[三种架构总览](implementations.md)。

所有数据由本仓库实测（`--release` 构建，结果是确定性的），DRAM 配置为
`configs/ddr4_2400.yaml`：DDR4-2400、单通道、`tCK ≈ 0.833 ns`、事务大小 64 B。
图的源文件在 `docs/figures/`，每个都渲染浅色与深色两份，跟随主题切换。

## 小 GEMM：规模一过缓冲容量就掉崖

16×16 阵列、fp32、256 KiB 片上缓冲、64 B/cycle，边长从 64 扫到 384：

<figure class="fig">
  <img class="fig-light" src="../assets/gemm-scale.svg" alt="16x16 fp32 阵列的整体利用率：边长到 224 见顶，256 掉到 1/3 并趴平">
  <img class="fig-dark" src="../assets/gemm-scale-dark.svg" alt="16x16 fp32 阵列的整体利用率：边长到 224 见顶，256 掉到 1/3 并趴平">
</figure>

- **爬坡段**：工作集还装得下，小规模时阵列填不满的问题随边长增大而缓解。
- **悬崖**：边长 256 时三个张量各占 256 KiB，正好等于缓冲容量，LRU 开始互相淘汰，
  stall 周期反超 compute 四倍，利用率一夜回到 17%。
- **趴平段**：再往上规模怎么涨，瓶颈都只剩 DRAM，加阵列或加频率都不能换回吞吐。

## LLM decode：批大小换吞吐

32×16、fp16、512 KiB、128 B/cycle，`N = K = 2048`，只改批大小 `M` 与数据流：

<figure class="fig">
  <img class="fig-light" src="../assets/decode-batch.svg" alt="decode 吞吐随批大小变化：M=64 见顶，M=128 顶满缓冲后掉头">
  <img class="fig-dark" src="../assets/decode-batch-dark.svg" alt="decode 吞吐随批大小变化：M=64 见顶，M=128 顶满缓冲后掉头">
</figure>

- **`M = 1` 时四条曲线几乎重合**：GEMV 形状下每个权重只服务一个激活，带宽被同一份
  权重吃满，数据流之间的差别被淹没。
- **批越大吞吐越高**：`M` 从 1 涨到 64，工作量涨 64 倍而总周期几乎不变，吞吐跟着涨
  四十多倍——这就是连续批处理（continuous batching）的全部收益。
- **`is` / `as-os` 提前封顶**：它们沿 `M` 折叠，`M` 一超过阵列宽度，每折都要把激活
  重读一遍，吞吐停在一条水平线上。
- **`M = 128` 集体掉头**：激活矩阵 128×2048 fp16 正好 512 KiB，顶满片上缓冲。
- **`ws` 与 `ws-os` 两条曲线完全重合**：一个 fold 的权重 tile 只有 1 KiB，本来就装得下，
  `ws` 在 fold 内已经复用了权重，再 pin 一份不省任何流量。驻留只在缓冲不够时才有用
  （见下一节 16 KiB 的对比）。

## 七种数据流：骨架定下界，驻留定量级

同一 GEMM 128×128×128、4×4 阵列、16 KiB 缓冲。工作集约 192 KiB，远大于缓冲，
非驻留算子会被 LRU 反复淘汰重读：

<figure class="fig">
  <img class="fig-light" src="../assets/dataflow-bars.svg" alt="七种数据流的 compute 与 stall 拆分：ws 的 stall 占四倍，ws-is 几乎全是 compute">
  <img class="fig-dark" src="../assets/dataflow-bars-dark.svg" alt="七种数据流的 compute 与 stall 拆分：ws 的 stall 占四倍，ws-is 几乎全是 compute">
</figure>

- **蓝色段几乎等长**：七种数据流只落在三套骨架上，compute 周期只差几千拍，也就是说
  骨架决定计算下界，柱子的长短几乎全由等 DRAM 的橙色段决定。
- **`ws` 最差**：什么都不 pin，权重 tile 在 `M` 循环里被反复淘汰，读流量是唯一数据的
  64 倍，stall 是 compute 的四倍。
- **`ws-os` 把读流量砍到 1/4，但仍慢于 `os` / `is`**：省下的是流量，骨架本身的
  compute 周期并没有变。
- **`ws-is` 是唯一把柱子几乎涂满蓝色的数据流**：激活与权重各读一次，几乎与访存无关，
  吞吐接近计算上限。
- **`os` / `rs`、`is` / `as-os` 两两重合**：在这个规模下多 pin 一个操作数不再减少流量。

## MTP decode：小 M 选沿 M 折叠的骨架

MTP 的形状是 `M` 小、`N = K` 大。取 `N = K = 128`、16×16、fp16、16 KiB，扫描 `M`：

<figure class="fig">
  <img class="fig-light" src="../assets/mtp-sweep.svg" alt="MTP decode 吞吐随 token 数变化：is/as-os 起点最高，M 增大后 os 反超">
  <img class="fig-dark" src="../assets/mtp-sweep-dark.svg" alt="MTP decode 吞吐随 token 数变化：is/as-os 起点最高，M 增大后 os 反超">
</figure>

- **`M` 小于阵列高度时，`is` / `as-os` 最快**：它们沿 `K × M` 折叠，`M` 只占一列，
  `M` 翻倍不增加 compute 周期，起点就比 `ws` 高出一截。
- **`M` 变大后 `os` 反超**：`is` 骨架的 stall 涨得更快，`os` 沿 `M` 折叠的 compute
  优势开始兑现，两条线在 `M = 16` 附近交叉。
- **三条线都近似直线上升**：多做 token 几乎不额外付周期，这是 MTP 相对逐 token
  decode 的加速来源。

## 混合精度：权重位宽直接换带宽

同一 GEMM 64×64×64、16×16 阵列、16 KiB 缓冲、`ws`，只切 `--datapath`：

<figure class="fig">
  <img class="fig-light" src="../assets/precision-bars.svg" alt="三种数据通路的 DRAM 读/写流量：写恒为 16 KiB，读随权重位宽缩小">
  <img class="fig-dark" src="../assets/precision-bars-dark.svg" alt="三种数据通路的 DRAM 读/写流量：写恒为 16 KiB，读随权重位宽缩小">
</figure>

- **写段一样长**：输出按累加器宽度（fp32，4 B/元素）写回，与输入精度无关。
- **读段随权重位宽等比缩小**：fp32 → fp16 → int4，权重矩阵本身小 2 倍、8 倍。
- **W4A16 的收益是直接的**：读流量降到 fp32 的 1/10，总周期随之缩短，吞吐翻一倍多——
  访存受限时降低权重位宽比换阵列形状更划算。

单个配置只是设计空间里的一个点。判断「该加 DRAM 通道还是加计算集群」，看的是把算术强度和
可达性能画在同一张对数平面上的屋顶：通道数决定斜线、集群数决定水平上限，两线交点（脊点）
就是分界。推导与实测点见 [片上并行与张量布局 §5](onchip-parallelism.md#5-roofline)。

## 复现

```bash
cargo build --release

# 小 GEMM 的规模扫描
for s in 64 96 128 160 192 224 256 320 384; do
  ./target/release/tensorcore gemm --m $s --n $s --k $s --json
done

# decode：批大小 x 数据流
for m in 1 2 4 8 16 32 64 128; do
  for df in ws os is as-os; do
    ./target/release/tensorcore gemm \
      --height 32 --width 16 --datapath fp16 --sram-kb 512 \
      --bytes-per-cycle 128 --dataflow $df --m $m --n 2048 --k 2048 --json
  done
done

# 七种数据流横评（128x128x128，4x4，16 KiB SRAM）
for df in ws os is ws-os ws-is as-os rs; do
  ./target/release/tensorcore gemm \
    --height 4 --width 4 --sram-kb 16 \
    --dataflow $df --m 128 --n 128 --k 128 --json
done

# MTP decode 扫描（N=K=128，16x16，fp16，16 KiB SRAM）
for m in 1 2 4 8 16; do
  for df in ws os is ws-os ws-is as-os rs; do
    ./target/release/tensorcore gemm \
      --height 16 --width 16 --datapath fp16 --sram-kb 16 \
      --dataflow $df --m $m --n 128 --k 128 --json
  done
done

# 混合精度数据通路对比（64x64x64，ws，16 KiB SRAM）
for dp in fp32 fp16 fp16xint4; do
  ./target/release/tensorcore gemm \
    --height 16 --width 16 --sram-kb 16 --dataflow ws \
    --datapath $dp --m 64 --n 64 --k 64 --json
done

# 重新生成曲线（每个图浅色 + 深色两份）
for f in gemm-scale decode-batch dataflow-bars mtp-sweep precision-bars; do
  typst compile docs/figures/$f.typ docs/assets/$f.svg -f svg
  typst compile --input dark=1 docs/figures/$f.typ docs/assets/$f-dark.svg -f svg
done
```
