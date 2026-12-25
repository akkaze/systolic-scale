// 三种形状下三族组织的吞吐：等面积（256 MAC/cycle）配置，柱长按同形状下
// 脉动最优变体的吞吐归一化，柱尾给出绝对 GOPS。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (形状, [(组织, 相对吞吐, GOPS)])
#let groups = (
  ($256^3$, (("脉动 ws", 1.0, 374), ("MX 32×8", 0.39, 147), ("外积 16×16", 0.25, 92))),
  ($1024^3$, (("脉动 ws-is", 1.0, 529), ("MX 32×8", 0.28, 149), ("外积 16×16", 0.18, 96))),
  ("decode", (("脉动 os", 1.0, 12.2), ("MX 32×8", 0.19, 2.3), ("外积 16×16", 0.49, 6.0))),
)

#let W = 9.2
#let H = 4.0
#let x0 = 2.65
#let x1 = W - 2.25
#let y0 = 0.78
#let y1 = H - 0.55
#let nbars = 9
#let row-h = (y1 - y0) / nbars
#let bar-h = row-h * 0.62
#let X = v => x0 + v * (x1 - x0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for v in (0, 0.5, 1.0) {
    line((X(v), y0 - 0.06), (X(v), y1 + 0.06), stroke: 0.4pt + c-grid)
    content((X(v), y0 - 0.24), tick([#(v * 100)%]), anchor: "north")
  }
  content(((x0 + x1) / 2, y0 - 0.62), note([相对吞吐（同形状脉动最优变体 = 100%）]), anchor: "north")

  let colors = (series.at(0), series.at(2), series.at(3))
  let i = 0
  for (shape, bars) in groups {
    for (j, (name, rel, gops)) in bars.enumerate() {
      let yc = y1 - row-h * (i + 0.5)
      let c = colors.at(j)
      rect((X(0), yc - bar-h / 2), (X(rel), yc + bar-h / 2), fill: c, stroke: none)
      content((x0 - 0.12, yc), text(size: 8.5pt)[#raw(name)], anchor: "east")
      content(
        (X(rel) + 0.1, yc),
        text(size: 8pt, fill: c-muted)[#gops GOPS],
        anchor: "west",
      )
      i += 1
    }
    // 组名放在最左侧，与柱标签之间留出空隙
    content(
      (0.10, y1 - row-h * (i - 1.5)),
      text(size: 9pt)[#shape],
      anchor: "west",
    )
    // 形状之间的分隔线
    if i < nbars {
      line((0.06, y1 - row-h * i), (x1, y1 - row-h * i), stroke: 0.4pt + c-grid)
    }
  }
}))
