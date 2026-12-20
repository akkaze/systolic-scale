# 数据流与架构模板

内置四种数据流。每种架构都是**参数化模板**：阵列尺寸、SRAM、元素位宽、带宽、
数据流都可以单独覆盖。

## WS：权重驻留

```d2
direction: right
pe: PE 阵列 {
  style.fill: "#0f172a"
  style.stroke: "#2dd4bf"
  style.font-color: "#e2e8f0"
  w: 权重 (B) {
    shape: cylinder
    style.fill: "#134e4a"
    style.stroke: "#2dd4bf"
    style.font-color: "#ccfbf1"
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
  style.fill: "#134e4a"
  style.stroke: "#fbbf24"
  style.font-color: "#fef3c7"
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
  style.fill: "#0f172a"
  style.stroke: "#2dd4bf"
  style.font-color: "#e2e8f0"
  act: 激活 (A) {
    shape: cylinder
    style.fill: "#134e4a"
    style.stroke: "#2dd4bf"
    style.font-color: "#ccfbf1"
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
  style.fill: "#0f172a"
  style.stroke: "#fbbf24"
  style.font-color: "#e2e8f0"

  x: 激活 A[m,k] {
    shape: cylinder
    style.fill: "#134e4a"
    style.stroke: "#2dd4bf"
    style.font-color: "#ccfbf1"
    note: 在阵列中固定整个 N 循环
  }
  pe: MAC 阵列 {
    shape: hexagon
    style.fill: "#1f2a44"
    style.stroke: "#2dd4bf"
    style.font-color: "#fbbf24"
    note: 部分和原地累加
  }
  w: 权重 B[k,n] {
    style.fill: "#1e293b"
    style.stroke: "#38bdf8"
    style.font-color: "#e2e8f0"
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

## WS-OS：权重驻留 + 输出驻留

```d2
direction: down

h: 批量 GEMM (M>1) {
  style.fill: "#0f172a"
  style.stroke: "#2dd4bf"
  style.font-color: "#e2e8f0"

  w: 权重 B[k,n] {
    shape: cylinder
    style.fill: "#134e4a"
    style.stroke: "#2dd4bf"
    style.font-color: "#ccfbf1"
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
    style.fill: "#1e293b"
    style.stroke: "#38bdf8"
    style.font-color: "#e2e8f0"
  }
  w -> pe
  x -> pe
  pe -> out: 输出 C
}
```

调度顺序为 `(n, k, m)`：权重 tile 在 `m` 循环开始时取一次，`m` 内循环中固定在 PE。
适合连续批处理（continuous batching）等 `M > 1` 的场景。

## 五种数据流一览（grid）

```d2
flows: 数据流对比 {
  grid-rows: 2
  grid-columns: 3
  grid-gap: 24

  ws: WS\n权重驻留
  os: OS\n输出驻留
  is: IS\n输入驻留
  wsos: WS-OS\n权重+输出驻留
  asos: AS-OS\n激活+输出驻留 (decode)
}
```

## 模板一览

| preset        | 数据流 | 阵列   | SRAM   | 元素 | B/cycle |
|---------------|--------|--------|--------|------|---------|
| `scale-ws`    | ws     | 16x16  | 256KiB | 4    | 64      |
| `scale-os`    | os     | 16x16  | 256KiB | 4    | 64      |
| `scale-is`    | is     | 16x16  | 256KiB | 4    | 64      |
| `llm-decode`  | as-os  | 32x16  | 512KiB | 2    | 128     |
| `llm-prefill` | ws     | 32x32  | 1MiB   | 2    | 256     |

```bash
# 模板 + 任意覆盖
systolic-scale gemm --preset llm-decode --width 32 --sram-kb 1024 \
    --m 1 --n 4096 --k 4096
```

自定义数据流名也接受：`ws`、`os`、`is`、`ws-os`（别名 `hybrid`、`wsos`）、
`as-os`（别名 `asos`）。
