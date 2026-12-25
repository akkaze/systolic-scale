// 混合精度数据通路的 DRAM 流量：64x64x64、16x16、16 KiB SRAM、ws 数据流。
// 读流量随权重位宽缩小，写流量恒为累加器宽度（fp32 -> 4 B/元素）。
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

// (数据通路, 读 KiB, 写 KiB, 总周期, 吞吐 GOPS)
#let rows = (
  ("fp32", 80, 16, 8104, 77.7),
  ("fp16", 40, 16, 4855, 129.6),
  ("fp16xint4", 8, 16, 3477, 181.0),
)

#let W = 8.6
#let H = 2.6
#let x0 = 1.6
#let x1 = W - 2.45
#let y0 = 0.65
#let y1 = H - 0.45
#let row-h = (y1 - y0) / rows.len()
#let bar-h = row-h * 0.5
#let X = kb => x0 + kb / 100 * (x1 - x0)

#publish(canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for kb in (0, 25, 50, 75, 100) {
    line((X(kb), y0 - 0.06), (X(kb), y1 + 0.06), stroke: 0.4pt + c-grid)
    content((X(kb), y0 - 0.24), tick([#kb KiB]), anchor: "north")
  }

  for (i, (name, read, write, cycles, gops)) in rows.enumerate() {
    let yc = y1 - row-h * (i + 0.5)
    content((x0 - 0.12, yc), text(size: 8.5pt)[#raw(name)], anchor: "east")

    rect(
      (X(0), yc - bar-h / 2),
      (X(read), yc + bar-h / 2),
      fill: series.at(0),
      stroke: none,
    )
    rect(
      (X(read), yc - bar-h / 2),
      (X(read + write), yc + bar-h / 2),
      fill: series.at(2),
      stroke: none,
    )

    // 读段足够宽时才写在柱内，否则挪到柱子上方，避免压住左侧名称
    if read >= 34 {
      content(
        (X(read) - 0.1, yc),
        text(size: 8pt, fill: white)[#read KiB],
        anchor: "east",
      )
    } else {
      content(
        (X(read) + 0.06, yc + bar-h / 2 + 0.04),
        tick([#read KiB]),
        anchor: "south-west",
      )
    }

    content(
      (X(read + write) + 0.14, yc + 0.10),
      text(size: 8pt)[#cycles 周期],
      anchor: "west",
    )
    content(
      (X(read + write) + 0.14, yc - 0.13),
      text(size: 8pt, fill: series.at(1))[#gops GOPS],
      anchor: "west",
    )
  }

  let legend = (("DRAM 读", series.at(0)), ("DRAM 写", series.at(2)))
  for (i, (name, color)) in legend.enumerate() {
    let lx = x0 + 0.1 + i * 1.7
    rect((lx, y1 + 0.14), (lx + 0.26, y1 + 0.32), fill: color, stroke: none)
    content((lx + 0.34, y1 + 0.23), text(size: 8.5pt)[#name], anchor: "west")
  }
}))
