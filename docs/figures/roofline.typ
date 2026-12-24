// Roofline of the channel x cluster design space.
//
// Two renders share this source; the page swaps them with the color scheme:
//   typst compile docs/figures/roofline.typ docs/assets/roofline.svg -f svg
//   typst compile --input dark=1 docs/figures/roofline.typ docs/assets/roofline-dark.svg -f svg
//   typst compile docs/figures/roofline.typ /tmp/roofline.png -f png --ppi 150
//
// Axes are log-log; the mapping into canvas coordinates is done explicitly so
// tick positions and labels are exact. Numbers are the measured ones from
// docs/memory-parallelism.md (32x32 array, fp32, DDR4-2400, 1.25 GHz):
//   peak per cluster    2 * 32 * 32 * 1.25 GHz    = 2560 GOPS
//   per-channel stream  13.6 B/cycle               = 17 GB/s
//   GEMM 128x2048x2048 intensity                   = 12.6 FLOP/B

#let dark = sys.inputs.at("dark", default: "0") == "1"
#let c-panel = if dark { rgb("#232a33") } else { rgb("#fbfbfb") }
#let c-frame = if dark { rgb("#5c6773") } else { rgb("#999999") }
#let c-grid = if dark { rgb("#39424e") } else { rgb("#dddddd") }
#let c-roof = if dark { rgb("#9aa7b4") } else { rgb("#555555") }
#let c-muted = if dark { rgb("#9aa7b4") } else { rgb("#555555") }
#let c-fg = if dark { rgb("#dfe6ee") } else { rgb("#1a1a1a") }
#let ch-color = if dark {
  ("1": rgb("#f0a24b"), "4": rgb("#c08ce8"), "8": rgb("#5aa9e6"), "16": rgb("#3ddc9a"))
} else {
  ("1": rgb("#b26a00"), "4": rgb("#7a5195"), "8": rgb("#1f77b4"), "16": rgb("#0f8b6c"))
}

#set page(width: auto, height: auto, margin: 10pt, fill: if dark { none } else { rgb("#ffffff") })
#set text(size: 9pt, fill: c-fg)

#import "@preview/cetz:0.4.2": canvas, draw

// Data domain: log10 of intensity (FLOP/B) and of performance (GOPS).
#let xmin = -1.0
#let xmax = 3.0
#let ymin = 1.0
#let ymax = 4.35
#let W = 9.2
#let H = 5.3
#let X = li => (li - xmin) / (xmax - xmin) * W
#let Y = lp => (lp - ymin) / (ymax - ymin) * H

#let channels = ((1, 17.0), (4, 68.0), (8, 136.0), (16, 272.0))
#let clusters = ((1, 2560.0), (2, 5120.0), (4, 10240.0))

#canvas({
  import draw: *

  // Frame.
  rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

  // Grid and ticks.
  for li in (-1, 0, 1, 2, 3) {
    line((X(li), 0), (X(li), H), stroke: 0.4pt + c-grid)
    content((X(li), -0.30), [$10^#li$], anchor: "north")
  }
  for lp in (1, 2, 3, 4) {
    line((0, Y(lp)), (W, Y(lp)), stroke: 0.4pt + c-grid)
    content((-0.14, Y(lp)), [$10^#lp$], anchor: "east")
  }
  content((W / 2, -0.78), [Arithmetic intensity (FLOP/byte)], anchor: "north")
  content(
    (-1.05, H / 2),
    std.rotate(-90deg)[Attainable performance (GOPS)],
    anchor: "center",
  )

  // Bandwidth roofs: log10(P) = log10(I) + log10(B), clipped to the frame.
  // Labels go into a legend: the four lines are less than one text line apart
  // at the right edge, so inline labels would collide with each other.
  for (ch, b) in channels {
    let lb = calc.log(b, base: 10)
    let lo = calc.max(xmin, ymin - lb)
    let hi = calc.min(xmax, ymax - lb)
    line(
      (X(lo), Y(lo + lb)),
      (X(hi), Y(hi + lb)),
      stroke: 1.4pt + ch-color.at(str(ch)),
    )
  }

  let legend-x = 5.4
  let legend-y = 1.38
  for (i, (ch, _)) in channels.enumerate() {
    let row = if i < 2 { i } else { i - 2 }
    let col = if i < 2 { 0 } else { 1 }
    let lx = legend-x + col * 2.0
    let ly = legend-y - row * 0.32
    line((lx, ly), (lx + 0.5, ly), stroke: 1.4pt + ch-color.at(str(ch)))
    content(
      (lx + 0.62, ly),
      text(size: 8.5pt, fill: c-fg)[#ch ch],
      anchor: "west",
    )
  }

  // Compute ceilings.
  for (p, peak) in clusters {
    let lp = calc.log(peak, base: 10)
    line((0, Y(lp)), (W, Y(lp)), stroke: (paint: c-roof, thickness: 1pt, dash: "dashed"))
    content(
      (0.12, Y(lp) + 0.10),
      [#p cluster#if p > 1 [s]: #calc.round(peak) GOPS],
      anchor: "south-west",
    )
  }

  // The detailed ridge-point view is a separate figure.
  content(
    (W - 0.15, 0.22),
    text(size: 8pt, fill: c-muted)[diagonal: DRAM bandwidth],
    anchor: "south-east",
  )
  content(
    (W - 0.15, 0.54),
    text(size: 8pt, fill: c-muted)[horizontal: compute ceiling],
    anchor: "south-east",
  )
})
