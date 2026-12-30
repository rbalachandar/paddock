# ruff: noqa: E501
"""Plain-SVG helpers shared by the figure scripts (no dependencies)."""

from pathlib import Path

OUT = Path(__file__).parent
SURF, INK, INK2, GRID, BOX, EDGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#f1f0ec", "#c9c8c2"
BLUE, ORANGE = "#2a78d6", "#eb6834"
GREY = "#8a8984"
FONT = 'font-family="system-ui,-apple-system,sans-serif"'


def svg(w, h, body, label):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" {FONT} role="img" aria-label="{label}">'
        f'<rect width="{w}" height="{h}" fill="{SURF}"/>' + "".join(body) + "</svg>"
    )


def text(x, y, s, size=14, weight=400, fill=INK, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'


def lines(x, y, rows, size=14, gap=19, fill=INK, anchor="start", weight=400):
    return "".join(text(x, y + i * gap, r, size, weight, fill, anchor) for i, r in enumerate(rows))


def box(x, y, w, h, fill=BOX, stroke=EDGE, rx=10):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )


def arrow(x1, y1, x2, y2, color=INK2):
    """A line with a head that points along the line, whatever its direction."""
    import math

    ang = math.atan2(y2 - y1, x2 - x1)
    bx, by = x2 - 10 * math.cos(ang), y2 - 10 * math.sin(ang)  # the head starts 10px before the tip
    px, py = -math.sin(ang) * 5.5, math.cos(ang) * 5.5
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="2"/>'
        f'<polygon points="{x2},{y2} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" fill="{color}"/>'
    )


def title(t, sub=None):
    return [text(40, 44, t, 22, 600), *([text(40, 68, sub, 14, 400, INK2)] if sub else [])]


# status chips (icon + label, never colour alone); status palette from the dataviz reference
GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
