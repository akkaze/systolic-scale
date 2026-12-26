// MTP decode：吞吐随预测 token 数的变化，N=K=128、16x16、fp16、16 KiB SRAM。
// is / as-os 沿 M 折叠，M 小的时候 compute 周期固定；ws 沿 K x N 折叠，起点更低。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (M, 吞吐 GOPS)
#let ws = ((1, 9.9), (2, 19.3), (4, 36.9), (8, 69.0), (16, 122.0))
#let os = ((1, 12.6), (2, 24.9), (4, 48.6), (8, 92.6), (16, 171.8))
#let is_ = ((1, 13.8), (2, 27.3), (4, 52.8), (8, 97.7), (16, 168.9))

#let W = 8.6
#let H = 3.9
#let x0 = 1.0
#let x1 = W - 0.3
#let y0 = 0.6
#let y1 = H - 0.5
#let X = m => x0 + calc.log(m, base: 2) / 4 * (x1 - x0)
#let Y = g => y0 + g / 180 * (y1 - y0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for g in (0, 60, 120, 180) {
    line((x0, Y(g)), (x1, Y(g)), stroke: 0.4pt + c-grid)
    content((x0 - 0.1, Y(g)), tick(str(g)), anchor: "east")
  }
  for m in (1, 2, 4, 8, 16) {
    content((X(m), y0 - 0.2), tick(str(m)), anchor: "north")
  }
  content(((x0 + x1) / 2, y0 - 0.6), note([每步预测 token 数 $M$（对数刻度）]), anchor: "north")
  content((0.22, (y0 + y1) / 2), std.rotate(-90deg)[吞吐（GOPS）], anchor: "center")

  let draw-series(pts, color, dash: none) = {
    line(
      ..pts.map(((m, g)) => (X(m), Y(g))),
      stroke: (paint: color, thickness: 1.6pt, dash: dash),
    )
    for (m, g) in pts {
      circle((X(m), Y(g)), radius: 0.06, fill: color, stroke: none)
    }
  }

  draw-series(ws, series.at(0))
  draw-series(os, series.at(1))
  draw-series(is_, series.at(2))
  // as-os 与 is 数值相同
  draw-series(is_, series.at(3), dash: "dashed")

  let legend = (
    ("ws", series.at(0), none),
    ("os / rs", series.at(1), none),
    ("is / as-os", series.at(2), none),
  )
  for (i, (name, color, dash)) in legend.enumerate() {
    let ly = y1 - 0.14 - i * 0.28
    line(
      (x0 + 0.18, ly),
      (x0 + 0.66, ly),
      stroke: (paint: color, thickness: 1.6pt, dash: dash),
    )
    content((x0 + 0.76, ly), text(size: 8.5pt)[#name], anchor: "west")
  }

  // M 增大后 os 超过 is：标出交叉点附近的两条曲线
  content((X(16) - 0.12, Y(171.8) + 0.12), tick([172]), anchor: "south-east")
  content((X(16) + 0.12, Y(168.9) - 0.06), tick([169]), anchor: "north-west")
  content(
    (x1 - 0.05, Y(40)),
    text(size: 8pt, fill: c-muted)[M 变大后 \ os 反超 is],
    anchor: "east",
  )
}))
