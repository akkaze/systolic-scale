// 七种数据流的 compute / stall 拆分：128x128x128、4x4 阵列、16 KiB SRAM。
// 同一条横轴按周期计，柱长就是总周期；蓝色段越短，数据流越受访存拖累。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (数据流, compute 周期, stall 周期, 吞吐 GOPS)，按总周期从长到短排列
#let rows = (
  ("ws", 141311, 586949, 6.9),
  ("ws-os", 141311, 129656, 18.6),
  ("os", 137215, 51596, 26.7),
  ("rs", 137215, 51596, 26.7),
  ("is", 141311, 46740, 26.8),
  ("as-os", 141311, 46740, 26.8),
  ("ws-is", 141311, 9057, 33.5),
)

#let W = 9.2
#let H = 3.9
#let x0 = 1.25
#let x1 = W - 1.35
#let y0 = 0.72
#let y1 = H - 0.62
#let row-h = (y1 - y0) / rows.len()
#let bar-h = row-h * 0.52
#let X = c => x0 + c / 760000 * (x1 - x0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for c in (0, 200000, 400000, 600000) {
    line((X(c), y0 - 0.06), (X(c), y1 + 0.06), stroke: 0.4pt + c-grid)
    content((X(c), y0 - 0.24), tick([#(c / 1000)k]), anchor: "north")
  }
  content((x1, y0 - 0.24), tick([周期]), anchor: "north-east")

  for (i, (name, comp, stall, gops)) in rows.enumerate() {
    let yc = y1 - row-h * (i + 0.5)
    content((x0 - 0.12, yc), text(size: 8.5pt)[#raw(name)], anchor: "east")

    // compute 段短，stall 段长：两段共用一条基线
    rect(
      (X(0), yc - bar-h / 2),
      (X(comp), yc + bar-h / 2),
      fill: series.at(0),
      stroke: none,
    )
    rect(
      (X(comp), yc - bar-h / 2),
      (X(comp + stall), yc + bar-h / 2),
      fill: series.at(2),
      stroke: none,
    )

    // 吞吐放在柱尾，读者不必回查表格
    content(
      (X(comp + stall) + 0.12, yc),
      text(size: 8.5pt, fill: c-muted)[#gops GOPS],
      anchor: "west",
    )
  }

  // 图例
  let legend = (("compute", series.at(0)), ("stall（等 DRAM）", series.at(2)))
  for (i, (name, color)) in legend.enumerate() {
    let lx = x0 + 0.1 + i * 2.05
    rect((lx, y1 + 0.22), (lx + 0.28, y1 + 0.42), fill: color, stroke: none)
    content((lx + 0.38, y1 + 0.32), text(size: 8.5pt)[#name], anchor: "west")
  }
}))
