// Shared palette and text setup for the measured-result charts.
//
// Every chart is rendered twice so the page can swap it with the palette:
//   typst compile docs/figures/<name>.typ docs/assets/<name>.svg -f svg
//   typst compile --input dark=1 docs/figures/<name>.typ docs/assets/<name>-dark.svg -f svg
//   typst compile docs/figures/<name>.typ /tmp/<name>.png -f png --ppi 150
//
// The numbers baked into the charts come from the sweeps listed in
// docs/results.md ("复现"); rerun those commands before regenerating figures.

#let dark = sys.inputs.at("dark", default: "0") == "1"

#let c-panel = if dark { rgb("#232a33") } else { rgb("#fbfbfb") }
#let c-frame = if dark { rgb("#5c6773") } else { rgb("#999999") }
#let c-grid = if dark { rgb("#39424e") } else { rgb("#dddddd") }
#let c-fg = if dark { rgb("#dfe6ee") } else { rgb("#1a1a1a") }
#let c-muted = if dark { rgb("#9aa7b4") } else { rgb("#555555") }
#let c-band = if dark { rgb("#2c3540") } else { rgb("#eef2f5") }

// Series colours are picked to stay apart in grayscale as well as in colour:
// the dark variants are the lighter tints of the same hues.
#let series = if dark {
  (
    rgb("#5aa9e6"),
    rgb("#3ddc9a"),
    rgb("#f0a24b"),
    rgb("#c08ce8"),
    rgb("#e58a8a"),
    rgb("#56b6c2"),
    rgb("#b0a08a"),
  )
} else {
  (
    rgb("#1f77b4"),
    rgb("#0f8b6c"),
    rgb("#b26a00"),
    rgb("#7a5195"),
    rgb("#c0392b"),
    rgb("#00838f"),
    rgb("#7a6a55"),
  )
}

// Page and text rules have to reach the document scope, so the charts apply
// this with `#show: setup` instead of calling it as a plain function.
#let setup(doc) = {
  set page(
    width: auto,
    height: auto,
    margin: 10pt,
    fill: if dark { none } else { rgb("#ffffff") },
  )
  set text(size: 9pt, fill: c-fg, font: ("Noto Sans CJK SC", "Noto Sans CJK JP"))
  doc
}

// Tick label style shared by all charts.
#let tick(body) = text(size: 8pt, fill: c-muted, body)
#let note(body) = text(size: 8pt, fill: c-muted, body)

// The site draws every figure at its natural size (see docs/stylesheets), so a
// chart has to be authored at the size it should appear on the page. The charts
// here were laid out for ~9 cm; `publish` scales the finished drawing — strokes
// and type included — to the size that reads well in a ~35 rem column, without
// touching any coordinate inside it. Use it as `#publish(canvas({...}))`.
#let grow = 1.18
#let publish(body) = scale(grow * 100%, reflow: true, origin: top + left, body)
