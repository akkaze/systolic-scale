// 小 K 的启动代价：compute 周期相对理想下界（256x256 输出、16x16 阵列、
// 256 MAC/cycle）。纵轴是「实际 compute 周期 / 理想周期」，1.0 就是零开销。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

#let ws = ((1, 18.9), (4, 4.7), (16, 1.2), (64, 1.2), (256, 1.2))
#let mx = ((1, 3.0), (4, 1.5), (16, 1.1), (64, 1.0), (256, 1.0))
#let outer = ((1, 1.0), (4, 1.0), (16, 1.0), (64, 1.0), (256, 1.0))

#let W = 8.6
#let H = 3.8
#let x0 = 1.15
#let x1 = W - 0.45
#let y0 = 0.62
#let y1 = H - 0.55
// K 取 1..256 的 4 倍刻度，正好铺满 log2 横轴
#let X = k => x0 + calc.log(k, base: 2) / 8 * (x1 - x0)
#let Y = r => y0 + r / 20 * (y1 - y0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for r in (0, 5, 10, 15, 20) {
    line((x0, Y(r)), (x1, Y(r)), stroke: 0.4pt + c-grid)
    content((x0 - 0.1, Y(r)), tick(str(r) + "×"), anchor: "east")
  }
  for k in (1, 4, 16, 64, 256) {
    content((X(k), y0 - 0.2), tick(str(k)), anchor: "north")
  }
  content(((x0 + x1) / 2, y0 - 0.6), note([归约深度 $K$（对数刻度）]), anchor: "north")
  content(
    (0.22, (y0 + y1) / 2),
    std.rotate(-90deg)[compute 周期 / 理想周期],
    anchor: "center",
  )

  // 理想下界
  line(
    (x0, Y(1.0)),
    (x1, Y(1.0)),
    stroke: (paint: c-muted, thickness: 0.9pt, dash: "dashed"),
  )
  content((x1 - 0.05, Y(1.0) + 0.1), note([理想下界]), anchor: "south-east")

  let series-line(pts, color, dash: none) = {
    line(
      ..pts.map(((k, r)) => (X(k), Y(r))),
      stroke: (paint: color, thickness: 1.6pt, dash: dash),
    )
    for (k, r) in pts {
      circle((X(k), Y(r)), radius: 0.055, fill: color, stroke: none)
    }
  }

  series-line(ws, series.at(0))
  series-line(mx, series.at(3))
  series-line(outer, series.at(2))

  let legend = (
    ("脉动 ws", series.at(0), none),
    ("外积", series.at(2), none),
    ("MX 32×8", series.at(3), none),
  )
  for (i, (name, color, dash)) in legend.enumerate() {
    let lx = x1 - 1.85
    let ly = y1 - 0.16 - i * 0.28
    line((lx, ly), (lx + 0.42, ly), stroke: (paint: color, thickness: 1.6pt, dash: dash))
    content((lx + 0.52, ly), text(size: 8.5pt)[#name], anchor: "west")
  }
}))
