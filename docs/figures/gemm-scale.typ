// 小 GEMM 的利用率悬崖：16x16、fp32、256 KiB SRAM、64 B/cycle。
// 数据来自 docs/results.md「小 GEMM 的悬崖」一节的扫描命令。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (边长, 整体利用率 %)
#let pts = (
  (64, 23.6),
  (96, 31.1),
  (128, 37.9),
  (160, 44.0),
  (192, 48.1),
  (224, 52.8),
  (256, 16.6),
  (320, 17.0),
  (384, 17.2),
)

#let W = 8.5
#let H = 3.9
#let x0 = 1.22
#let x1 = W - 0.25
#let y0 = 0.62
#let y1 = H - 0.62
// 边长取 48..400，利用率取 0..60%
#let X = s => x0 + (s - 48) / (400 - 48) * (x1 - x0)
#let Y = u => y0 + u / 60 * (y1 - y0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  // 超出缓冲容量的区域先铺底色，网格再画在上面
  rect((X(240), y0), (x1, y1), fill: c-band, stroke: none)

  for u in (0, 20, 40, 60) {
    line((x0, Y(u)), (x1, Y(u)), stroke: 0.4pt + c-grid)
    content((x0 - 0.12, Y(u)), tick(str(u) + "%"), anchor: "east")
  }
  for s in (64, 128, 192, 256, 320, 384) {
    line((X(s), y0), (X(s), y1), stroke: 0.4pt + c-grid)
    content((X(s), y0 - 0.22), tick(str(s)), anchor: "north")
  }
  content(((x0 + x1) / 2, y0 - 0.62), note([方阵边长 $M = N = K$]), anchor: "north")
  content(
    (0.24, (y0 + y1) / 2),
    std.rotate(-90deg)[整体利用率],
    anchor: "center",
  )

  // 实测曲线
  line(
    ..pts.map(((s, u)) => (X(s), Y(u))),
    stroke: 1.6pt + series.at(0),
  )
  for (s, u) in pts {
    circle((X(s), Y(u)), radius: 0.065, fill: series.at(0), stroke: none)
  }

  // 悬崖两侧各标一个点，中间的分界用虚线指出
  content((X(224) - 0.05, Y(52.8) + 0.16), tick([52.8%]), anchor: "south")
  content((X(320) + 0.05, Y(17.0) + 0.16), tick([17%]), anchor: "south")
  line(
    (X(244), y0),
    (X(244), y1),
    stroke: (paint: series.at(4), thickness: 1pt, dash: "dashed"),
  )
  content(
    (X(244) + 0.12, y1 - 0.08),
    text(size: 8pt, fill: series.at(4))[工作集 3 × 256 KiB \
超过 256 KiB 缓冲],
    anchor: "north-west",
  )
}))
