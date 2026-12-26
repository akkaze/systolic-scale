"""Keep d2 diagrams at the size they were drawn at.

The plugin wraps every diagram in an outer ``<svg>`` that carries only a
``viewBox`` — no ``width``/``height``. A replaced element that has an aspect
ratio but no intrinsic width takes the width of its containing block, so on a
desktop a diagram is stretched far past its drawing size (a 371 px diagram
becomes an ~800 px one and its labels outgrow the body text), while a phone
column shrinks it back to something sane.

d2 draws one user unit per CSS pixel, so the width in the outer ``viewBox`` is
the size the diagram was meant to be read at. This hook turns that into a
``max-width``; the stylesheet keeps ``width: 100%``, so a wide screen shows the
diagram at its natural size and a narrow one still shrinks it to fit.
"""

import re

# An opening <svg ...> tag. Only d2's outer element carries role="img"; the
# icons from the theme are 24-unit squares and must keep their own sizing.
_SVG_TAG = re.compile(r"<svg\b[^>]*>", re.S)
_VIEWBOX_WIDTH = re.compile(r'viewBox="[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]')


def _cap(match: "re.Match[str]") -> str:
    tag = match.group(0)
    if 'role="img"' not in tag or "max-width:" in tag:
        return tag
    box = _VIEWBOX_WIDTH.search(tag)
    if box is None:
        return tag
    cap = f"max-width:{float(box.group(1)):.0f}px;"
    if 'style="' in tag:
        return tag.replace('style="', 'style="' + cap, 1)
    return tag.replace("<svg", f'<svg style="{cap}"', 1)


def on_page_content(html: str, page: object = None, config: object = None, files: object = None) -> str:
    return _SVG_TAG.sub(_cap, html)
