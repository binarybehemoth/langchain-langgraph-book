"""House style and a tiny SVG writer for the book's figures.

Figures print 4.1 inches wide in black and white, so the style
is fixed here: black and five grays, one accent color that never
carries meaning alone, Arial, and no text smaller than 0.026
times the width of the viewBox (21 units in an 800-unit figure,
about 7.5 pt on paper). Text widths are estimated from the
standard Helvetica/Arial character widths, so boxes fit their
labels without a font file.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

FONT = "Arial, Helvetica, sans-serif"
BLACK, DARK, MID, GRAY, LIGHT, PALE = (
    "#000", "#333", "#666", "#999", "#ccc", "#eee")
ACCENT = "#1f6f8b"
MIN_FONT = 0.026  # smallest font size, as a fraction of width

# Advance widths of Helvetica/Arial, 1/1000 em, ASCII 32-126.
_WIDTHS = (
    278, 278, 355, 556, 556, 889, 667, 191,  # sp ! " # $ % & '
    333, 333, 389, 584, 278, 333, 278, 278,   # ( ) * + , - . /
    556, 556, 556, 556, 556, 556, 556, 556,   # 0-7
    556, 556, 278, 278, 584, 584, 584, 556,   # 8 9 : ; < = > ?
    1015, 667, 667, 722, 722, 667, 611, 778,  # @ A-G
    722, 278, 500, 667, 556, 833, 722, 778,   # H-O
    667, 778, 722, 667, 611, 722, 667, 944,   # P-W
    667, 667, 611, 278, 278, 278, 469, 556,   # X Y Z [ \ ] ^ _
    333, 556, 556, 500, 556, 556, 278, 556,   # ` a-g
    556, 222, 222, 500, 222, 833, 556, 556,   # h-o
    556, 556, 333, 500, 278, 556, 500, 722,   # p-w
    500, 500, 500, 334, 260, 334, 584,        # x y z { | } ~
)

_SWAPS = {chr(0x2018): "'", chr(0x2019): "'",
          chr(0x201C): '"', chr(0x201D): '"',
          chr(0x2013): "-", chr(0x2014): "-",
          chr(0x2026): "...", chr(0xA0): " "}


def min_font(width: float) -> int:
    """The smallest font size allowed in a figure this wide."""
    return math.ceil(MIN_FONT * width - 1e-9)


def clean(text: object) -> str:
    """Plain ASCII on one line (curly quotes made straight)."""
    s = str(text)
    for old, new in _SWAPS.items():
        s = s.replace(old, new)
    s = "".join(c if 32 <= ord(c) < 127 else
                (" " if c in "\n\r\t" else "?") for c in s)
    return re.sub(r" {2,}", " ", s).strip()


def text_width(text: str, size: float,
               bold: bool = False) -> float:
    """Estimated width of text at a font size, in user units."""
    units = sum(_WIDTHS[ord(c) - 32] if 32 <= ord(c) < 127
                else 556 for c in text)
    return units * size / 1000 * (1.08 if bold else 1.0)


def shorten(text: str, size: float, max_width: float) -> str:
    """Cut text with '...' so that it fits max_width."""
    if text_width(text, size) <= max_width:
        return text
    while text and text_width(text + "...", size) > max_width:
        text = text[:-1]
    return text.rstrip() + "..."


def truncate(text: str, max_chars: int) -> str:
    """Cut text to max_chars characters, ending in '...'."""
    if len(text) <= max_chars:
        return text
    return text[:max(1, max_chars - 3)].rstrip() + "..."


# Where a name may break, best first: before ".method" or after
# a space or colon; after "_", "-" or "/"; between camelCase.
_BREAKS = (
    r"(?<=[A-Za-z0-9_])(?=\.[A-Za-z_])|(?<=[ :])",
    r"(?<=[_\-/])",
    r"(?<=[a-z0-9])(?=[A-Z])",
)


def _split(text: str, level: int) -> list[str]:
    return [p for p in re.split(_BREAKS[level], text) if p]


def _fill(pieces: list[str], size: float,
          max_width: float) -> list[str]:
    lines: list[str] = []
    for piece in pieces:
        if lines and text_width(lines[-1] + piece,
                                size) <= max_width:
            lines[-1] += piece
        else:
            lines.append(piece)
    return lines


def wrap(label: str, size: float, max_width: float,
         max_lines: int = 3) -> list[str]:
    """Break a name into lines that fit max_width.

    Breaks fall before a ".method" or after a space or colon,
    then after "_", "-" or "/", then between camelCase words;
    the last resort is a cut with '...'.
    """
    pieces = [label]
    for level in range(len(_BREAKS)):
        out: list[str] = []
        for p in pieces:
            fits = text_width(p, size) <= max_width
            out += [p] if fits else _split(p, level)
        pieces = out
        lines = _fill(pieces, size, max_width)
        if all(text_width(x, size) <= max_width for x in lines):
            break
    lines = [x.strip() for x in lines if x.strip()]
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + ["".join(
            lines[max_lines - 1:])]
    return [shorten(x, size, max_width) for x in lines] or [""]


def wrap_words(text: str, size: float, max_width: float,
               max_lines: int = 2) -> list[str]:
    """Wrap prose at spaces (a word too long for a line breaks
    after '(' or ',', then after '_', '-', '/' or '='); cut the
    last line with '...'."""
    pieces: list[str] = []
    for word in text.split(" "):
        parts = [word]
        for rule in (r"(?<=[(,])", r"(?<=[_\-/=])"):
            if all(text_width(p, size) <= max_width
                   for p in parts):
                break
            parts = [q for p in parts for q in re.split(rule, p)
                     if q]
        pieces += parts[:-1] + [parts[-1] + " "]
    lines = _fill(pieces, size, max_width)
    lines = [x.strip() for x in lines if x.strip()] or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [" ".join(
            lines[max_lines - 1:])]
    return [shorten(x, size, max_width) for x in lines]


def num(x: float) -> str:
    """A coordinate as short, stable text."""
    s = f"{x:.1f}"
    s = s[:-2] if s.endswith(".0") else s
    return "0" if s == "-0" else s


def esc(text: str) -> str:
    """Escape text for XML."""
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


class Svg:
    """Collects SVG elements; `render()` returns the document."""

    def __init__(self, width: float) -> None:
        self.width = width
        self.items: list[str] = []
        self.texts: list[tuple[float, float, float, float]] = []

    def rect(self, x: float, y: float, w: float, h: float, *,
             rx: float = 0, fill: str = "#fff",
             stroke: str | None = BLACK, sw: float = 2,
             dash: str | None = None) -> None:
        a = (f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" '
             f'height="{num(h)}"')
        if rx:
            a += f' rx="{num(rx)}"'
        a += f' fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{num(sw)}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        self.items.append(a + "/>")

    def path(self, d: str, *, stroke: str = BLACK, sw: float = 2,
             dash: str | None = None, fill: str = "none") -> None:
        a = (f'<path d="{d}" fill="{fill}" stroke="{stroke}" '
             f'stroke-width="{num(sw)}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        self.items.append(a + "/>")

    def circle(self, x: float, y: float, r: float, *,
               fill: str = BLACK, stroke: str = BLACK,
               sw: float = 2) -> None:
        self.items.append(
            f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}" '
            f'fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{num(sw)}"/>')

    def arrow(self, x: float, y: float, dx: float, dy: float,
              size: float, fill: str = BLACK) -> None:
        """A filled arrowhead with its tip at (x, y)."""
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        bx, by = x - ux * size, y - uy * size
        hw = size * 0.45
        pts = [(x, y), (bx - uy * hw, by + ux * hw),
               (bx + uy * hw, by - ux * hw)]
        p = " ".join(f"{num(a)},{num(b)}" for a, b in pts)
        self.items.append(
            f'<polygon points="{p}" fill="{fill}"/>')

    def text(self, x: float, y: float, s: str, size: float, *,
             anchor: str = "middle", fill: str = BLACK,
             bold: bool = False) -> None:
        """Text whose vertical middle is at y."""
        base = y + size * 0.35
        a = (f'<text x="{num(x)}" y="{num(base)}" '
             f'font-size="{num(size)}"')
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        if bold:
            a += ' font-weight="bold"'
        if fill != BLACK:
            a += f' fill="{fill}"'
        self.items.append(f"{a}>{esc(s)}</text>")
        w = text_width(s, size, bold)
        left = {"start": x, "middle": x - w / 2, "end": x - w}
        self.texts.append((left[anchor], y - size * 0.6, w,
                           size * 1.2))

    def render(self, height: float) -> str:
        """The complete SVG document."""
        w, h = num(self.width), num(math.ceil(height))
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'viewBox="0 0 {w} {h}" '
                f'font-family="{FONT}">')
        bg = f'<rect width="{w}" height="{h}" fill="#fff"/>'
        return "\n".join([head, bg, *self.items, "</svg>"]) + "\n"


def save(svg_text: str, path: str | Path) -> Path:
    """Write an SVG file (UTF-8, no BOM, \\n line ends)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg_text)
    return p
