// decode 吞吐随批大小的变化：32x16、fp16、512 KiB SRAM、128 B/cycle、N=K=2048。
// 四条曲线同源，M=128 处工作集（128x2048 fp16 = 512 KiB）顶满缓冲，吞吐掉头。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (M, 吞吐 GOPS)
#let ws = (
  (1, 9.6), (2, 19.0), (4, 37.6), (8, 73.6),
  (16, 141.0), (32, 262.0), (64, 453.6), (128, 180.2),
)
#let os = (
  (1, 12.2), (2, 24.1), (4, 48.1), (8, 95.7),
  (16, 189.4), (32, 371.8), (64, 539.4), (128, 201.1),
)
#let is_ = (
  (1, 14.3), (2, 28.6), (4, 57.1), (8, 113.6),
  (16, 224.5), (32, 224.4), (64, 224.5), (128, 224.5),
)

#let W = 9.2
#let H = 4.3
#let x0 = 0.95
#let x1 = W - 0.3
#let y0 = 0.6
#let y1 = H - 0.55
#let X = m => x0 + calc.log(m, base: 2) / 7 * (x1 - x0)
#let Y = g => y0 + g / 600 * (y1 - y0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  // M=128 之后工作集顶满 512 KiB 缓冲，先把这一带铺底色，网格再压上去
  rect((X(75), y0), (x1, y1), fill: c-band, stroke: none)

  for g in (0, 200, 400, 600) {
    line((x0, Y(g)), (x1, Y(g)), stroke: 0.4pt + c-grid)
    content((x0 - 0.1, Y(g)), tick(str(g)), anchor: "east")
  }
  for m in (1, 2, 4, 8, 16, 32, 64, 128) {
    content((X(m), y0 - 0.2), tick(str(m)), anchor: "north")
  }
  content(((x0 + x1) / 2, y0 - 0.62), note([批大小 $M$（对数刻度）]), anchor: "north")
  content((0.22, (y0 + y1) / 2), std.rotate(-90deg)[吞吐（GOPS）], anchor: "center")

  let draw-series(pts, color, label, dash: none) = {
    line(
      ..pts.map(((m, g)) => (X(m), Y(g))),
      stroke: (paint: color, thickness: 1.6pt, dash: dash),
    )
    for (m, g) in pts {
      circle((X(m), Y(g)), radius: 0.06, fill: color, stroke: none)
    }
  }

  draw-series(ws, series.at(0), "ws")
  draw-series(os, series.at(1), "os")
  draw-series(is_, series.at(2), "is")
  // as-os 与 is 在每个 M 上完全相同：用虚线叠在同一条曲线上
  draw-series(is_, series.at(3), "as-os", dash: "dashed")

  // 图例放在左上角的空白处
  let legend = (
    ("ws", series.at(0), none),
    ("os", series.at(1), none),
    ("is", series.at(2), none),
    ("as-os（与 is 重合）", series.at(3), "dashed"),
  )
  for (i, (name, color, dash)) in legend.enumerate() {
    let ly = y1 - 0.16 - i * 0.30
    line(
      (x0 + 0.22, ly),
      (x0 + 0.72, ly),
      stroke: (paint: color, thickness: 1.6pt, dash: dash),
    )
    content((x0 + 0.82, ly), text(size: 8.5pt)[#name], anchor: "west")
  }

  // 峰值标一处；右侧底色带内说明为什么掉头
  content((X(64) - 0.1, Y(539.4) + 0.14), tick([539]), anchor: "south-east")
  content(
    (x1 - 0.06, y0 + 0.16),
    text(size: 8pt, fill: series.at(4))[512 KiB 缓冲装不下 → 吞吐掉头],
    anchor: "south-east",
  )
}))
