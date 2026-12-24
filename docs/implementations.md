# 三种架构总览

> 本页是三种架构的入口与对比：分层、共同数学对象、参数归属、差异表。
> 每族的细节各占一页：[脉动阵列](systolic.md) · [MX tensor core](mxcore.md) ·
> [广播外积](outer.md)。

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
上，再把三个维度中的一个铺到时间（拍）上，剩下的维度送进阵列当数据流。三页细节
都用同一顺序展开：先写它真正计算的式子，再写每拍算什么、算多少拍，最后才是性能
与代价分析。

| 记号 | 含义 |
|------|------|
| $H \times W$ | 脉动阵列的行 × 列 |
| $R \times C$ | 外积阵列的行 × 列（`--height` / `--width`） |
| $V$, $N_{PE}$, $R_{\text{reuse}}$ | MX 的点积深度、并行点积单元数、A 行复用深度 |
| $P_c$ | 脉动阵列的集群数 |
| $b_A,b_W,b_C$ | 激活、权重、累加器位宽 |
| $p$ | MX 的打包因子（同一通道装几个元素） |
| $L$ | 一条 DRAM 事务的字节数（默认 64 B） |

## 三种架构

- [脉动阵列](systolic.md)：$H\times W$ 阵列，demand 矩阵逐拍驱动，`ws` / `os` /
  `is` 三套骨架加四种驻留变体。
- [MX tensor core](mxcore.md)：$V\times N_{PE}$ 点积阵列，tile 循环 + 每 32 元素
  共享一个 `E8M0` 指数。
- [广播外积](outer.md)：$R\times C$ 阵列，每拍一次秩 1 更新，累加器全在本地。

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

## 通用约束

脉动的约束在[数据流与架构模板](dataflows.md)，MX 的约束（vector-size 与 block
的整除关系等）在 [MX tensor core](mxcore.md) 页末；外积只要求两个维度非零。
