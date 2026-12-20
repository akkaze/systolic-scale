# 数据流与架构模板

内置七种数据流。每种架构都是**参数化模板**：阵列尺寸、SRAM、元素位宽、带宽、
数据流都可以单独覆盖。

下面的阵列图都用 D2 grid 画成矩阵：`grid-rows` / `grid-columns` 就是阵列的
`m` / `n` 方向，每个格子是一个 PE，格子里第二行标出该单元驻留的数据。青色圆柱
表示驻留在 PE 或阵列中、跨循环复用的 tile，白底节点表示每拍从 SRAM/DRAM 读入的
流式数据，箭头表示数据的注入与阵列内部的流动。

## 时序模型：demand 矩阵

仿真不是逐 PE 建模，而是按 SCALE-Sim 的方式为每种数据流生成三张 **demand 矩阵**
（ifmap / filter / ofmap）：行是周期，列是阵列的行 / 列端口，`-1` 表示该拍这个
端口不需要数据（bubble）。算子先按阵列尺寸折叠成 fold，再对流水线做 skew，因此
**矩阵行数就是计算周期数**，而实际在跑的是 Ramulator 提供的 DRAM 时序。

七个数据流由「骨架 + 驻留」两部分组合而成：

| 数据流 | 骨架（折叠方式） | 驻留在阵列 | 说明 |
|--------|------------------|------------|------|
| `ws`   | 权重驻留：行沿 `K`、列沿 `N`，`M` 逐拍流过 | 无 | SCALE-Sim `ws` |
| `os`   | 输出驻留：行沿 `M`、列沿 `N`，`K` 逐拍流过 | 无 | SCALE-Sim `os` |
| `is`   | 输入驻留：行沿 `K`、列沿 `M`，`N` 逐拍流过 | 激活 | SCALE-Sim `is` |
| `ws-os`| 同 `ws` | filter | 权重不再逐 fold 重读 |
| `ws-is`| 同 `ws` | 激活 + filter | 两个算子各只读一次 |
| `as-os`| 同 `is` | 激活 + 部分和 | decode 映射 |
| `rs`   | 同 `os` | filter | Eyeriss 行驻留 |

`ws`/`os`/`is` 的周期数、SRAM 访问次数、映射效率与计算利用率与 SCALE-Sim 报告
逐项一致；其余四个是同一套骨架加上不同的驻留策略（被驻留的行只从 DRAM 读一次、
且不占片上缓冲容量），因此在工作集超过 SRAM 时 DRAM 流量明显更低。

## WS：权重驻留

每个 PE 在 `m` 内循环中固定一份权重，激活沿行向右流动，部分和沿列向下累积。

```d2
a: "激活 A[m,k]" {
  shape: cylinder
  style.fill: "#ccfbf1"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"
}

arr: "WS 阵列 3×3\nw 驻留" {
  grid-rows: 3
  grid-columns: 3
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  p00: "PE(0,0)\nw[0,0]"
  p01: "PE(0,1)\nw[0,1]"
  p02: "PE(0,2)\nw[0,2]"
  p10: "PE(1,0)\nw[1,0]"
  p11: "PE(1,1)\nw[1,1]"
  p12: "PE(1,2)\nw[1,2]"
  p20: "PE(2,0)\nw[2,0]"
  p21: "PE(2,1)\nw[2,1]"
  p22: "PE(2,2)\nw[2,2]"
}

c: "输出 C[m,n]" {
  shape: hexagon
  style.fill: "#e0f2fe"
  style.stroke: "#38bdf8"
  style.font-color: "#1e293b"
}

a -> arr.p00: 行注入
a -> arr.p10
a -> arr.p20

arr.p00 -> arr.p01
arr.p01 -> arr.p02
arr.p00 -> arr.p10
arr.p10 -> arr.p20

arr.p22 -> c
```

权重 tile 在 `m` 内循环中保持驻留，激活流式读取。适合 `M` 较大的 prefill。

## OS：输出驻留

每个 PE 的累加器在 `k` 循环中原地累加，激活沿行、权重沿列广播进来。

```d2
a: "激活 A[m,k]"
b: "权重 B[k,n]"

arr: "OS 阵列 3×3\nacc 驻留" {
  grid-rows: 3
  grid-columns: 3
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#f59e0b"
  style.font-color: "#92400e"

  p00: "PE(0,0)\nacc[0,0]"
  p01: "PE(0,1)\nacc[0,1]"
  p02: "PE(0,2)\nacc[0,2]"
  p10: "PE(1,0)\nacc[1,0]"
  p11: "PE(1,1)\nacc[1,1]"
  p12: "PE(1,2)\nacc[1,2]"
  p20: "PE(2,0)\nacc[2,0]"
  p21: "PE(2,1)\nacc[2,1]"
  p22: "PE(2,2)\nacc[2,2]"
}

c: "输出 C[m,n]" {
  shape: hexagon
  style.fill: "#fef3c7"
  style.stroke: "#f59e0b"
  style.font-color: "#92400e"
}

b -> arr.p00: 列广播\n每列同理
a -> arr.p00: 行广播\n每行同理

arr -> c: 累加结束写回
```

部分和在阵列中跨 K 分块累加，A/B 均流式读取。

## IS：输入驻留

每个 PE 固定一份激活，权重自右向左流过阵列。

```d2
b: "权重 B[k,n] 流式"

arr: "IS 阵列 3×3\na 驻留" {
  grid-rows: 3
  grid-columns: 3
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  p00: "PE(0,0)\na[0,0]"
  p01: "PE(0,1)\na[0,1]"
  p02: "PE(0,2)\na[0,2]"
  p10: "PE(1,0)\na[1,0]"
  p11: "PE(1,1)\na[1,1]"
  p12: "PE(1,2)\na[1,2]"
  p20: "PE(2,0)\na[2,0]"
  p21: "PE(2,1)\na[2,1]"
  p22: "PE(2,2)\na[2,2]"
}

c: "输出 C[m,n]" {
  shape: hexagon
  style.fill: "#e0f2fe"
  style.stroke: "#38bdf8"
  style.font-color: "#1e293b"
}

b -> arr.p02: 自右注入
arr.p02 -> arr.p01
arr.p01 -> arr.p00

arr.p00 -> c
```

激活 tile 在 `n` 内循环中复用，权重流式读取。

## AS-OS：面向 LLM decode 的混合架构

```d2
x: "激活 A[m,k]\n在阵列中固定" {
  shape: cylinder
  style.fill: "#ccfbf1"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"
}

w: "权重 B[k,n]\n流式，占主导带宽" {
  style.fill: "#ffffff"
  style.stroke: "#38bdf8"
  style.font-color: "#1e293b"
}

arr: "AS-OS 阵列 3×3\nx 固定 + acc 原地累加" {
  grid-rows: 3
  grid-columns: 3
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  p00: "PE(0,0)\nacc[0,0]"
  p01: "PE(0,1)\nacc[0,1]"
  p02: "PE(0,2)\nacc[0,2]"
  p10: "PE(1,0)\nacc[1,0]"
  p11: "PE(1,1)\nacc[1,1]"
  p12: "PE(1,2)\nacc[1,2]"
  p20: "PE(2,0)\nacc[2,0]"
  p21: "PE(2,1)\nacc[2,1]"
  p22: "PE(2,2)\nacc[2,2]"
}

c: "输出 C[m,n]" {
  shape: hexagon
  style.fill: "#e0f2fe"
  style.stroke: "#38bdf8"
  style.font-color: "#1e293b"
}

x -> arr.p00: 广播到全部 PE
w -> arr.p02: 每 (k,n) 只读一次
arr -> c: 原地累加后写回
```

调度顺序为 `(k, n, m)`：

1. 激活 tile 在阵列中固定，整个 `n` 循环内复用；
2. 权重从 DRAM 流过，每个 `(k, n)` 只读一次；
3. 部分和留在阵列的累加器里，K 方向全部累完才写出一次输出，不走 partial-sum
   读-改-写。

这正是 decode 场景的关键：`M = 1`（或很小）、`K` 与 `N` 很大，瓶颈是权重带宽，
激活值很小、应当常驻，输出必须原地累加。MTP（multi-token prediction）decode 就是
把 `M` 取成一步要预测的 token 数，对应 `llm-mtp-decode` 模板（默认 4 个 token）。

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

`acc[]` 跨 `k0` 循环存活，因此 K 分块不产生 partial-sum 往返。模拟器里的
`as-os` 采用输入驻留骨架：阵列行方向沿 `K` 折叠、列方向沿 `M` 折叠，`N` 个
filter 逐拍流过，因此 `B_K` 就是阵列高度，不需要按 SRAM 预算再切一次。

### 广播

广播发生在 `broadcast` 那一行：`x_tile[kk]` 是一个标量，要同时进入 `B_M`
条乘加通道，信号流是「1 → `B_M`」的扇出，硬件上是一条广播总线或组播 NoC。

```d2
x: "x_tile[kk] 标量" {
  shape: cylinder
  style.fill: "#ccfbf1"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"
}

lanes: "MAC 通道矩阵 1×B_M\nacc 每 lane 驻留" {
  grid-rows: 1
  grid-columns: 4
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  l0: "lane 0\nacc[0] += w[0][kk] · x"
  l1: "lane 1\nacc[1] += w[1][kk] · x"
  l2: "…\n…"
  l3: "lane B_M-1\nacc[B_M-1] += w[B_M-1][kk] · x"
}

w: "w_tile[j][kk]"

out: "y[m0 : m0+B_M]"

x -> lanes.l0: 1 → B_M 扇出
w -> lanes.l3: 每 lane 独立一份
lanes -> out: K 循环结束后写回
```

口径展开到端口后，广播总线是一个 `1 → B_M` 的组播：一行是总线端口，一行是
MAC 通道，一行是累加器，三者按列对齐。

```d2
src: "x_tile[kk]"

fan: "" {
  grid-rows: 3
  grid-columns: 4
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  b0: "总线端口 p0"
  b1: "总线端口 p1"
  b2: "…"
  b3: "总线端口 p{B_M-1}"

  l0: "MAC lane 0"
  l1: "MAC lane 1"
  l2: "…"
  l3: "MAC lane B_M-1"

  a0: "acc[0]"
  a1: "acc[1]"
  a2: "…"
  a3: "acc[B_M-1]"
}

src -> fan.b0: 扇出
src -> fan.b1
src -> fan.b2
src -> fan.b3

fan.b0 -> fan.l0
fan.b1 -> fan.l1
fan.b2 -> fan.l2
fan.b3 -> fan.l3

fan.l0 -> fan.a0: 原地累加
fan.l1 -> fan.a1
fan.l2 -> fan.a2
fan.l3 -> fan.a3
```

## WS-OS：权重驻留 + 输出驻留

权重在 `m` 循环开始时取一次并固定在每个 PE 内，激活沿行广播，累加器原地累加。

```d2
w: "权重 B[k,n]\n在 m 循环内固定" {
  shape: cylinder
  style.fill: "#ccfbf1"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"
}

a: "激活 A[m,k] 流式" {
  style.fill: "#ffffff"
  style.stroke: "#38bdf8"
  style.font-color: "#1e293b"
}

arr: "WS-OS 阵列 3×3\nw 驻留 + acc 驻留" {
  grid-rows: 3
  grid-columns: 3
  grid-gap: 6
  style.fill: "#f8fafc"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  p00: "PE(0,0)\nw[0,0] · acc[0,0]"
  p01: "PE(0,1)\nw[0,1] · acc[0,1]"
  p02: "PE(0,2)\nw[0,2] · acc[0,2]"
  p10: "PE(1,0)\nw[1,0] · acc[1,0]"
  p11: "PE(1,1)\nw[1,1] · acc[1,1]"
  p12: "PE(1,2)\nw[1,2] · acc[1,2]"
  p20: "PE(2,0)\nw[2,0] · acc[2,0]"
  p21: "PE(2,1)\nw[2,1] · acc[2,1]"
  p22: "PE(2,2)\nw[2,2] · acc[2,2]"
}

c: "输出 C[m,n]" {
  shape: hexagon
  style.fill: "#e0f2fe"
  style.stroke: "#38bdf8"
  style.font-color: "#1e293b"
}

w -> arr.p00: m 循环开始取一次
a -> arr.p00: 行广播\n每行同理

arr.p22 -> c
```

调度顺序为 `(n, k, m)`：权重 tile 在 `m` 循环开始时取一次，`m` 内循环中固定在 PE。
适合连续批处理（continuous batching）等 `M > 1` 的场景。

## PE 阵列的 grid 表达

阵列本身就是二维矩阵：行方向广播激活、列方向流动权重，`(r, c)` 单元的有效时刻
是按 `r + c` 递增的对角波前，颜色越深表示 `t` 越大。

```d2
classes: {
  t0: {
    style: {
      fill: "#f0fdfa"
      stroke: "#99f6e4"
      font-color: "#0f172a"
    }
  }
  t1: {
    style: {
      fill: "#ccfbf1"
      stroke: "#2dd4bf"
      font-color: "#0f172a"
    }
  }
  t2: {
    style: {
      fill: "#5eead4"
      stroke: "#0d9488"
      font-color: "#0f172a"
    }
  }
  t3: {
    style: {
      fill: "#14b8a6"
      stroke: "#0f766e"
      font-color: "#f0fdfa"
    }
  }
}

pe: 4×4 阵列 · t = r + c {
  grid-rows: 4
  grid-columns: 4
  grid-gap: 6
  style.fill: "#ffffff"
  style.stroke: "#2dd4bf"
  style.font-color: "#134e4a"

  a00: "PE(0,0)\nt=0" {class: t0}
  a01: "PE(0,1)\nt=1" {class: t0}
  a02: "PE(0,2)\nt=2" {class: t1}
  a03: "PE(0,3)\nt=3" {class: t1}

  a10: "PE(1,0)\nt=1" {class: t0}
  a11: "PE(1,1)\nt=2" {class: t1}
  a12: "PE(1,2)\nt=3" {class: t1}
  a13: "PE(1,3)\nt=4" {class: t2}

  a20: "PE(2,0)\nt=2" {class: t1}
  a21: "PE(2,1)\nt=3" {class: t1}
  a22: "PE(2,2)\nt=4" {class: t2}
  a23: "PE(2,3)\nt=5" {class: t2}

  a30: "PE(3,0)\nt=3" {class: t1}
  a31: "PE(3,1)\nt=4" {class: t2}
  a32: "PE(3,2)\nt=5" {class: t2}
  a33: "PE(3,3)\nt=6" {class: t3}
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
| `llm-mtp-decode` | as-os | 32x32 | 1MiB  | 2    | 256     |
| `llm-prefill` | ws     | 32x32  | 1MiB   | 2    | 256     |
| `eyeriss-rs`  | rs     | 12x14  | 108KiB | 2    | 64      |
| `dual-stationary` | ws-is | 16x16 | 256KiB | 2  | 128     |

```bash
# 模板 + 任意覆盖
systolic-scale gemm --preset llm-decode --width 32 --sram-kb 1024 \
    --m 1 --n 4096 --k 4096

# MTP decode：token 数就是 M，省略 --m 时取模板默认值（4）
systolic-scale gemm --preset llm-mtp-decode --n 4096 --k 4096
systolic-scale gemm --preset llm-mtp-decode --m 8 --n 4096 --k 4096
```

自定义数据流名也接受：`ws`、`os`、`is`、`ws-os`（别名 `hybrid`、`wsos`）、
`as-os`（别名 `asos`、`is-os`）、`rs`（别名 `row`、`row-stationary`）、
`ws-is`（别名 `wsis`、`dual`）。
