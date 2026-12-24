// Detailed ridge-point view for eight DRAM channels and one compute cluster.
//
// Two renders share this source:
//   typst compile docs/figures/roofline-ridge.typ docs/assets/roofline-ridge.svg -f svg
//   typst compile --input dark=1 docs/figures/roofline-ridge.typ docs/assets/roofline-ridge-dark.svg -f svg
//   typst compile docs/figures/roofline-ridge.typ /tmp/roofline-ridge.png -f png --ppi 180

#let dark = sys.inputs.at("dark", default: "0") == "1"
#let c-panel = if dark { rgb("#232a33") } else { rgb("#fbfbfb") }
#let c-frame = if dark { rgb("#5c6773") } else { rgb("#999999") }
#let c-grid = if dark { rgb("#39424e") } else { rgb("#dddddd") }
#let c-roof = if dark { rgb("#9aa7b4") } else { rgb("#555555") }
#let c-fg = if dark { rgb("#dfe6ee") } else { rgb("#1a1a1a") }
#let blue = if dark { rgb("#5aa9e6") } else { rgb("#1f77b4") }
#let red = if dark { rgb("#ff6b6b") } else { rgb("#c02020") }

#set page(width: auto, height: auto, margin: 10pt, fill: if dark { none } else { rgb("#ffffff") })
#set text(size: 10pt, fill: c-fg)

#import "@preview/cetz:0.4.2": canvas, draw

#let xmin = 0.0
#let xmax = 2.0
#let ymin = 2.0
#let ymax = 4.0
#let W = 9.2
#let H = 5.3
#let X = li => (li - xmin) / (xmax - xmin) * W
#let Y = lp => (lp - ymin) / (ymax - ymin) * H

#canvas({
  import draw: *

  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  for li in (0, 1, 2) {
    line((X(li), 0), (X(li), H), stroke: 0.4pt + c-grid)
    content((X(li), -0.30), [$10^#li$], anchor: "north")
  }
  for lp in (2, 3, 4) {
    line((0, Y(lp)), (W, Y(lp)), stroke: 0.4pt + c-grid)
    content((-0.14, Y(lp)), [$10^#lp$], anchor: "east")
  }
  content((W / 2, -0.78), [Arithmetic intensity (FLOP/byte)], anchor: "north")
  content(
    (-1.05, H / 2),
    std.rotate(-90deg)[Attainable performance (GOPS)],
    anchor: "center",
  )

  // One bandwidth roof: G = 136 I, and one compute roof: G = 2560.
  let lb = calc.log(136.0, base: 10)
  let lo = calc.max(xmin, ymin - lb)
  let hi = calc.min(xmax, ymax - lb)
  line((X(lo), Y(lo + lb)), (X(hi), Y(hi + lb)), stroke: 1.8pt + blue)

  let roof = calc.log(2560.0, base: 10)
  line((0, Y(roof)), (W, Y(roof)), stroke: (paint: c-roof, thickness: 1.2pt, dash: "dashed"))
  // Legend in the empty band below the bandwidth roof: inline labels would be
  // crossed by the 30-degree roof line and by the workload guide.
  let lx0 = 1.90
  line((lx0, 0.88), (lx0 + 0.65, 0.88), stroke: 1.8pt + blue)
  content((lx0 + 0.77, 0.88), text(size: 9pt)[8 channels: 136 GB/s], anchor: "west")
  line((lx0, 0.42), (lx0 + 0.65, 0.42), stroke: (paint: c-roof, thickness: 1.2pt, dash: "dashed"))
  content((lx0 + 0.77, 0.42), text(size: 9pt)[1 cluster: 2560 GOPS], anchor: "west")

  // The ridge is the exact intersection of the two roofs.
  let ridge = 2560.0 / 136.0
  let rx = X(calc.log(ridge, base: 10))
  let ry = Y(roof)
  line((rx, ry), (rx, 0), stroke: (paint: blue, thickness: 0.8pt, dash: "dotted"))
  circle((rx, ry), radius: 0.18, fill: c-panel, stroke: 1.0pt + blue)
  circle((rx, ry), radius: 0.11, fill: c-panel, stroke: 1.8pt + blue)
  content(
    (0.18, H - 0.18),
    text(fill: blue)[*Ridge point* \ $I^* = 18.8$ FLOP/B \ $G = 2560$ GOPS],
    anchor: "north-west",
  )
  line((2.75, H - 0.82), (rx - 0.18, ry + 0.18), stroke: 0.9pt + blue)

  // The workload sits to the left of the ridge; the solid point is measured.
  let li = calc.log(12.6, base: 10)
  line((X(li), 0), (X(li), H), stroke: (paint: red, thickness: 1.0pt, dash: "dashed"))
  content(
    (X(li) + 0.12, H - 0.12),
    text(fill: red)[workload \ $I = 12.6$],
    anchor: "north-west",
  )
  let measured = Y(calc.log(1398.3, base: 10))
  circle((X(li), measured), radius: 0.105, fill: blue, stroke: 0.6pt + c-fg)
  content(
    (X(1.25), measured - 0.22),
    [measured \ *1398 GOPS*],
    anchor: "north-west",
  )

})
