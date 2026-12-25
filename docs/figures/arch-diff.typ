// 三族差异矩阵：一列一个 family，一行一个比较维度。
// 配色与 arch-cycles / arch-smallk 一致：脉动蓝、MX 紫、外积橙。
//
// 两种版式：宽屏是 3 列矩阵，窄屏（手机）是每个 family 一张卡、卡内六行，
// 免得矩阵被压到读不出来：
//   typst compile docs/figures/arch-diff.typ docs/assets/arch-diff.svg -f svg
//   typst compile --input dark=1 docs/figures/arch-diff.typ docs/assets/arch-diff-dark.svg -f svg
//   typst compile --input narrow=1 docs/figures/arch-diff.typ docs/assets/arch-diff-narrow.svg -f svg
//   typst compile --input narrow=1 --input dark=1 docs/figures/arch-diff.typ docs/assets/arch-diff-narrow-dark.svg -f svg
#import "chart-kit.typ": *

#show: setup
#import "@preview/cetz:0.4.2": canvas, draw

#let narrow = sys.inputs.at("narrow", default: "0") == "1"

#let families = (
  (
    "脉动阵列",
    [$H times W$，demand 矩阵逐拍驱动],
    series.at(0),
  ),
  (
    "MX tensor core",
    [$V times N_("PE")$，32 元素共享 `E8M0`],
    series.at(3),
  ),
  (
    "广播外积",
    [$R times C$，每拍一次秩 1 更新],
    series.at(2),
  ),
)

#let rows = (
  (
    "计算对象",
    [tile 内 $H times W$ 个 $C$ 元素],
    [tile 内 $R_("reuse") times N_("PE")$ 个 $C$ 元素],
    [tile 内 $R times C$ 个 $C$ 元素],
  ),
  (
    "一拍退休",
    [一行 demand，每端口 1 元素],
    [一个 beat：$V dot N_("PE") dot p$ MAC],
    [一次外积：$R dot C$ MAC],
  ),
  (
    "归约维去哪",
    [`ws` / `is` 进阵列，`os` 在 fold 内流过],
    [折成 beat，共 $I$ 个],
    [摊进发射槽，共 $K$ 拍],
  ),
  (
    "每个 tile 的填充",
    [$H + W - 2$ 拍波前],
    [$R_("pipe") + O_("tile")$ 拍],
    [无，只在结尾付一次 $R_("pipe")$],
  ),
  (
    "片上访存粒度",
    [逐元素 → $L$ 字节行],
    [整 tile 字节 ÷ TCDM 带宽],
    [整 tile 字节 ÷ DRAM],
  ),
  (
    "额外代价",
    [bank 冲突、split-K 归约、\ 布局转换],
    [tile 流超过计算周期时挨饿],
    [无],
  ),
)

#let label-w = 2.95
#let col-x = 3.1
#let col-w = 4.35
#let top = 0.16
#let head-h = 0.8
#let row-h = 0.94
#let W = col-x + col-w * 3 + 0.15
#let H = top + head-h + 0.1 + row-h * rows.len() + 0.16

// 宽屏：3 列 × 6 行的矩阵
#let matrix() = {
  set text(size: 7.4pt)
  canvas({
    import draw: *

    let y(d) = H - d

    rect((0, 0), (W, H), fill: c-panel, stroke: 0.6pt + c-frame)

    // 表头：淡色块 + 同色下划线，深浅两套主题都成立
    for (i, (name, sub, color)) in families.enumerate() {
      let x = col-x + i * col-w
      rect(
        (x, y(top)),
        (x + col-w - 0.14, y(top + head-h)),
        fill: color.transparentize(86%),
        stroke: none,
        radius: 0.09,
      )
      line(
        (x + 0.02, y(top + head-h - 0.02)),
        (x + col-w - 0.16, y(top + head-h - 0.02)),
        stroke: 1.1pt + color,
      )
      content(
        (x + 0.14, y(top + 0.17)),
        text(size: 8.4pt, weight: "bold", name),
        anchor: "north-west",
      )
      content(
        (x + 0.14, y(top + 0.5)),
        box(width: (col-w - 0.42) * 1cm, text(size: 7.2pt, fill: c-muted, sub)),
        anchor: "north-west",
      )
    }

    for (r, (label, ..cells)) in rows.enumerate() {
      let yt = top + head-h + 0.1 + r * row-h
      if calc.odd(r) {
        rect(
          (0.05, y(yt)),
          (W - 0.05, y(yt + row-h)),
          fill: c-band,
          stroke: none,
          radius: 0.06,
        )
      }
      content(
        (0.16, y(yt + 0.17)),
        text(size: 7.4pt, weight: "medium", fill: c-muted, label),
        anchor: "north-west",
      )
      for (i, cell) in cells.enumerate() {
        content(
          (col-x + i * col-w + 0.14, y(yt + 0.17)),
          box(width: (col-w - 0.5) * 1cm, text(size: 7.2pt, cell)),
          anchor: "north-west",
        )
      }
    }
  })
}

// 窄屏：每个 family 一张卡，卡内把六个维度竖排，字号放大到正文大小
#let stacked() = {
  set page(margin: 3pt)
  set text(size: 9pt)
  block(width: 8.6cm, {
    for (i, (name, sub, color)) in families.enumerate() {
      if i > 0 { v(0.62em) }
      block(
        width: 100%,
        above: 0pt,
        below: 0pt,
        fill: c-band,
        stroke: (left: 3.5pt + color, rest: 0.4pt + c-grid),
        radius: 1.5pt,
        inset: (x: 0.6em, y: 0.55em),
        breakable: false,
        {
          text(size: 10pt, weight: "bold", name)
          h(0.45em)
          text(size: 8.6pt, fill: c-muted, sub)
          v(0.55em)
          grid(
            columns: (2.15cm, 1fr),
            column-gutter: 0.55em,
            row-gutter: 0.5em,
            ..rows
              .map(((label, ..cells)) => (
                text(size: 8.6pt, fill: c-muted, label),
                text(size: 9pt, cells.at(i)),
              ))
              .flatten(),
          )
        },
      )
    }
  })
}

#if narrow { stacked() } else { matrix() }
