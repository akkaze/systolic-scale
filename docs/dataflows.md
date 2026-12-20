# 数据流与架构模板

内置四种数据流。每种架构都是**参数化模板**：阵列尺寸、SRAM、元素位宽、带宽、
数据流都可以单独覆盖。

## WS：权重驻留

```d2
direction: right
pe: PE 阵列 {
  style.fill: "#eef2f7"
  style.stroke: "#2dd4bf"
  style.font-color: "#1e293b"
  w: 权重 (B) {
    shape: cylinder
    style.fill: "#ccfbf1"
    style.stroke: "#2dd4bf"
    style.font-color: "#134e4a"
  }
}
a: 激活 (A) 流过
c: 输出 (C)
a -> pe.w -> c
```

权重 tile 在 `m` 内循环中保持驻留，激活流式读取。适合 `M` 较大的 prefill。

## OS：输出驻留

```d2
direction: right
acc: 累加器 (C) {
  shape: hexagon
  style.fill: "#fef3c7"
  style.stroke: "#f59e0b"
  style.font-color: "#92400e"
}
a: 激活 (A)
b: 权重 (B)
a -> acc
b -> acc
```

部分和在阵列中跨 K 分块累加，A/B 均流式读取。

## IS：输入驻留

```d2
direction: left
pe: PE 阵列 {
  style.fill: "#eef2f7"
  style.stroke: "#2dd4bf"
  style.font-color: "#1e293b"
  act: 激活 (A) {
    shape: cylinder
    style.fill: "#ccfbf1"
    style.stroke: "#2dd4bf"
    style.font-color: "#134e4a"
  }
}
b: 权重 (B) 流过
pe.act -> b
```

激活 tile 在 `n` 内循环中复用，权重流式读取。

## AS-OS：面向 LLM decode 的混合架构

```d2
direction: down

decode: Decode (GEMV) M=1 {
  style.fill: "#eef2f7"
  style.stroke: "#fbbf24"
  style.font-color: "#1e293b"

  x: 激活 A[m,k] {
    shape: cylinder
    style.fill: "#ccfbf1"
    style.stroke: "#2dd4bf"
    style.font-color: "#134e4a"
    note: 在阵列中固定整个 N 循环
  }
  pe: MAC 阵列 {
    shape: hexagon
    style.fill: "#e0f2fe"
    style.stroke: "#2dd4bf"
    style.font-color: "#b45309"
    note: 部分和原地累加
  }
  w: 权重 B[k,n] {
    style.fill: "#ffffff"
    style.stroke: "#38bdf8"
    style.font-color: "#1e293b"
    note: 流式、占主导带宽
  }
  x -> pe
  w -> pe
  pe -> out: 输出 C
}
```

调度顺序为 `(k, n, m)`：

1. 激活 tile 在阵列中固定，整个 `n` 循环内复用；
2. 权重从 DRAM 流过，每个 `(k, n)` 只读一次；
3. 部分和在阵列中跨 K 分块累加，因此 **K 分块不会产生 partial-sum 写回**，
   而 `ws`/`is` 在 K 分块时需要读-改-写部分和。

这正是 decode 场景的关键：`M = 1`（或很小）、`K` 与 `N` 很大，瓶颈是权重带宽，
激活值很小、应当常驻，输出必须原地累加。

### 分块循环

设 `M` 按 `B_M` 分块（对应 `B_M` 个 PE 或 `B_M` 行累加器），`K` 按 `B_K` 分块：

```c
for (m0 = 0; m0 < M; m0 += BM) {            // 输出 tile
    float acc[BM] = {0};                    // OS：累加器驻留寄存器
    for (k0 = 0; k0 < K; k0 += BK) {
        load x_tile[BK]  from SRAM;         // AS：x 已在 SRAM，只读一次
        load w_tile[BM][BK] stream;         // 权重流式
        broadcast x_tile to BM lanes;       // ★ 广播
        for (kk = 0; kk < BK; ++kk)
            for (j = 0; j < BM; ++j)
                acc[j] += w_tile[j][kk] * x_tile[kk];
    }
    store y[m0 : m0+BM] = acc;
}
```

`acc[]` 跨 `k0` 循环存活，因此 K 分块不产生 partial-sum 往返；模拟器按
`B_K = ⌊SRAM 预算 / (阵列宽度 × 元素字节)⌋` 选取 `B_K` 并截断到 `K`。

### 广播

广播发生在 `broadcast` 那一行：`x_tile[kk]` 是一个标量，要同时进入 `B_M`
条乘加通道，信号流是「1 → `B_M`」的扇出，硬件上是一条广播总线或组播 NoC。

```d2
direction: right

scalar: "x_tile[kk] 标量"
bus: 广播总线\n(1 → B_M)
lanes: B_M 条 MAC 通道
w: "w_tile[j][kk]"
acc: "acc[j] 累加器"
out: "y[m0 : m0+B_M]"

scalar -> bus -> lanes: 扇出
w -> lanes: 每 lane 独立
lanes -> acc: 原地累加
acc -> out: K 循环结束后写回
```

口径展开到端口后，广播总线是一个 `1 → B_M` 的组播：

```d2
direction: right

src: "x_tile[kk]"
bus: 广播总线 {
  p0: p0
  p1: p1
  p2: "p2 …"
  p3: "p{B_M-1}"
}

lanes: MAC 通道 {
  l0: "lane 0"
  l1: "lane 1"
  l2: "…"
  l3: "lane B_M-1"
}

acc: 累加器 {
  a0: acc[0]
  a1: acc[1]
  a2: "…"
  a3: "acc[B_M-1]"
}

src -> bus.p0
bus.p0 -> lanes.l0
bus.p1 -> lanes.l1
bus.p2 -> lanes.l2
bus.p3 -> lanes.l3

lanes.l0 -> acc.a0
lanes.l1 -> acc.a1
lanes.l2 -> acc.a2
lanes.l3 -> acc.a3
```

## WS-OS：权重驻留 + 输出驻留

```d2
direction: down

h: 批量 GEMM (M>1) {
  style.fill: "#eef2f7"
  style.stroke: "#2dd4bf"
  style.font-color: "#1e293b"

  w: 权重 B[k,n] {
    shape: cylinder
    style.fill: "#ccfbf1"
    style.stroke: "#2dd4bf"
    style.font-color: "#134e4a"
    note: 在 PE 中固定整个 M 循环
  }
  pe: MAC 阵列 {
    shape: hexagon
    style.fill: "#1f2a44"
    style.stroke: "#2dd4bf"
    style.font-color: "#fbbf24"
    note: 部分和原地累加
  }
  x: 激活 A[m,k] {
    style.fill: "#ffffff"
    style.stroke: "#38bdf8"
    style.font-color: "#1e293b"
  }
  w -> pe
  x -> pe
  pe -> out: 输出 C
}
```

调度顺序为 `(n, k, m)`：权重 tile 在 `m` 循环开始时取一次，`m` 内循环中固定在 PE。
适合连续批处理（continuous batching）等 `M > 1` 的场景。

## 七种数据流一览（grid）

```d2
flows: 数据流对比 {
  grid-rows: 2
  grid-columns: 4
  grid-gap: 24

  ws: WS\n权重驻留
  os: OS\n输出驻留
  is: IS\n输入驻留
  wsos: WS-OS\n权重+输出驻留
  asos: AS-OS\n激活+输出驻留 (decode)
  rs: RS\n行驻留 (Eyeriss)
  wsis: WS-IS\n双驻留参考点
}
```

## PE 阵列的 grid 表达

阵列本身就是一个二维 grid：行方向广播激活、列方向流动权重，`(r, c)` 单元的
有效时刻是按 `r + c` 递增的对角波前。

```d2
pe: PE 阵列 4×4 {
  grid-rows: 4
  grid-columns: 4
  grid-gap: 8

  a00: "PE(0,0)"; a01: "PE(0,1)"; a02: "PE(0,2)"; a03: "PE(0,3)"
  a10: "PE(1,0)"; a11: "PE(1,1)"; a12: "PE(1,2)"; a13: "PE(1,3)"
  a20: "PE(2,0)"; a21: "PE(2,1)"; a22: "PE(2,2)"; a23: "PE(2,3)"
  a30: "PE(3,0)"; a31: "PE(3,1)"; a32: "PE(3,2)"; a33: "PE(3,3)"
}
```

填充阶段逐行注入激活、逐列注入权重，`t = r + c` 的单元同时工作；稳态阶段
每拍完成一整条对角线，因此一个 `h × w` tile 需要 `k + h + w - 2` 拍。

## 模板一览

| preset        | 数据流 | 阵列   | SRAM   | 元素 | B/cycle |
|---------------|--------|--------|--------|------|---------|
| `scale-ws`    | ws     | 16x16  | 256KiB | 4    | 64      |
| `scale-os`    | os     | 16x16  | 256KiB | 4    | 64      |
| `scale-is`    | is     | 16x16  | 256KiB | 4    | 64      |
| `llm-decode`  | as-os  | 32x16  | 512KiB | 2    | 128     |
| `llm-prefill` | ws     | 32x32  | 1MiB   | 2    | 256     |
| `eyeriss-rs`  | rs     | 12x14  | 108KiB | 2    | 64      |
| `dual-stationary` | ws-is | 16x16 | 256KiB | 2  | 128     |

```bash
# 模板 + 任意覆盖
systolic-scale gemm --preset llm-decode --width 32 --sram-kb 1024 \
    --m 1 --n 4096 --k 4096
```

自定义数据流名也接受：`ws`、`os`、`is`、`ws-os`（别名 `hybrid`、`wsos`）、
`as-os`（别名 `asos`、`is-os`）、`rs`（别名 `row`、`row-stationary`）、
`ws-is`（别名 `wsis`、`dual`）。
