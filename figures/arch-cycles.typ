// 等面积（256 MAC/cycle）下三种组织在 1024x1024x1024 上的周期构成。
// 16x16 fp16 脉动、16x16 fp16 外积、32x8 fp8 MX；512 KiB 缓冲、128 B/cycle。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (名称, compute, stall, 利用率 %, 吞吐 GOPS)，按总周期从长到短
#let rows = (
  ("外积 16×16", 4194303, 22783172, 15.5, 95.6),
  ("MX 32×8", 4202495, 13102720, 24.2, 149.0),
  ("脉动 ws", 4382719, 9391928, 30.4, 187.2),
  ("脉动 os", 4317183, 7645303, 35.1, 215.5),
  ("脉动 ws-is", 4382719, 492547, 86.0, 528.8),
)

#let W = 9.4
#let H = 3.6
#let x0 = 1.6
#let x1 = W - 2.45
#let y0 = 0.72
#let y1 = H - 0.55
#let row-h = (y1 - y0) / rows.len()
#let bar-h = row-h * 0.52
#let X = c => x0 + c / 28500000 * (x1 - x0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for c in (0, 10000000, 20000000) {
    line((X(c), y0 - 0.06), (X(c), y1 + 0.06), stroke: 0.4pt + c-grid)
    content((X(c), y0 - 0.24), tick([#(c / 1000000)M]), anchor: "north")
  }
  content((x1, y0 - 0.24), tick([周期]), anchor: "north-east")

  for (i, (name, comp, stall, util, gops)) in rows.enumerate() {
    let yc = y1 - row-h * (i + 0.5)
    content((x0 - 0.12, yc), text(size: 8.5pt)[#name], anchor: "east")

    rect((X(0), yc - bar-h / 2), (X(comp), yc + bar-h / 2), fill: series.at(0), stroke: none)
    rect((X(comp), yc - bar-h / 2), (X(comp + stall), yc + bar-h / 2), fill: series.at(2), stroke: none)

    content(
      (X(comp + stall) + 0.12, yc),
      text(size: 8.5pt, fill: c-muted)[#util% · #gops GOPS],
      anchor: "west",
    )
  }

  let legend = (("compute", series.at(0)), ("stall（等 DRAM）", series.at(2)))
  for (i, (name, color)) in legend.enumerate() {
    let lx = x0 + 0.1 + i * 2.05
    rect((lx, y1 + 0.18), (lx + 0.28, y1 + 0.38), fill: color, stroke: none)
    content((lx + 0.38, y1 + 0.28), text(size: 8.5pt)[#name], anchor: "west")
  }
}))
