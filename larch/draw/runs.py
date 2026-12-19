"""What ran when: a grid of super-steps, and swimlanes.

`steps` shows a graph run as the engine sees it: one column per
super-step, one row per node, a block where the node ran. Nodes
in one column ran side by side; the dashed line between columns
is the barrier where all of them must be done before the state
is merged and saved.

`lanes` shows who did what in which order: one horizontal lane
per party (process, database, shop), one column per event, and,
if asked, the moment at which the process was killed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from larch.draw.canvas import (
    ACCENT,
    BLACK,
    DARK,
    GRAY,
    LIGHT,
    PALE,
    Svg,
    clean,
    min_font,
    num,
    shorten,
    text_width,
    wrap_words,
)
from larch.draw.history import describe


def _columns(data: Any) -> list[tuple[str, list[str]]]:
    """(label, nodes that ran) per super-step, in order."""
    items = list(data)
    if items and isinstance(items[0], (tuple, list)) \
            and not hasattr(items[0], "config"):
        return [(str(s), [str(n) for n in names])
                for s, names in items]
    out = []
    for row in describe(items):
        names = [n.strip() for n in row["wrote"].split(",")]
        names = [n for n in names
                 if n and n not in ("START", "-", "input",
                                    "nothing")]
        if names and row["source"] == "loop":
            out.append((str(row["step"]), names))
    return out


def steps(data: Any, *, width: int = 800,
          nodes: Sequence[str] | None = None,
          highlight: Sequence[str] = ()) -> str:
    """SVG grid of nodes (rows) against super-steps (columns).

    data:      graph.get_state_history(config), or a list of
               (step, [node, ...]) with repeats for parallel
               copies of one node (shown as "x3")
    nodes:     row order; default: order of first appearance
    highlight: nodes drawn in the accent color
    """
    cols = _columns(data)
    if not cols:
        raise ValueError("no super-steps to draw")
    order = list(nodes or [])
    for _, names in cols:
        order += [n for n in dict.fromkeys(names)
                  if n not in order]
    W, k = width, width / 800
    size = min_font(W)
    margin = 16 * k
    left = min(0.34 * W, 24 * k + max(
        text_width(clean(n), size) for n in order))
    cw = (W - margin - left) / len(cols)
    rh, head = 44 * k, 44 * k
    top = margin + head
    bottom = top + rh * len(order)
    c = Svg(W)
    for i, name in enumerate(order):
        y = top + rh * i
        if i % 2 == 0:
            c.rect(margin, y, W - 2 * margin, rh, fill=PALE,
                   stroke=None)
        c.text(margin + 8 * k, y + rh / 2,
               shorten(clean(name), size, left - 16 * k), size,
               anchor="start")
    prefix = "step " if text_width(
        "step 10", size) < cw - 6 * k else ""
    for j, (label, names) in enumerate(cols):
        x = left + cw * j
        c.text(x + cw / 2, margin + head / 2,
               shorten(prefix + label, size, cw - 4 * k), size,
               fill=DARK)
        if j:
            c.path(f"M{num(x)},{num(margin + 8 * k)} "
                   f"V{num(bottom + 8 * k)}", stroke=DARK,
                   sw=2 * k,
                   dash=f"{num(7 * k)} {num(5 * k)}")
        for name in dict.fromkeys(names):
            y = top + rh * order.index(name)
            on = name in highlight
            c.rect(x + 8 * k, y + 8 * k, cw - 16 * k,
                   rh - 16 * k, rx=6 * k,
                   fill=ACCENT if on else DARK, stroke=BLACK,
                   sw=1.5 * k)
            if (n := names.count(name)) > 1:
                c.text(x + cw / 2, y + rh / 2, f"x{n}", size,
                       fill="#fff", bold=True)
    return c.render(bottom + 8 * k + margin)


def lanes(events: Sequence[tuple], names: Sequence[str], *,
          width: int = 800, kill: int | None = None,
          kill_label: str = "killed") -> str:
    """SVG swimlanes: who did what, in order, left to right.

    events: (lane, text) puts a box into a lane; (lane, text,
            other) adds an arrow from the box to another lane
    names:  the lanes, top to bottom
    kill:   draw the kill line before the event with this index
            (len(events): after the last one)
    """
    if not events:
        raise ValueError("no events to draw")
    for e in events:
        for lane in (e[0], *e[2:3]):
            if lane not in names:
                raise ValueError(f"unknown lane {lane!r}")
    W, k = width, width / 800
    size = min_font(W)
    margin, pad = 16 * k, 7 * k
    left = margin + 14 * k + max(
        text_width(clean(n), size, bold=True) for n in names)
    gap = 26 * k if kill is not None else 0.0
    cw = (W - margin - left - gap) / len(events)
    texts = [wrap_words(clean(e[1]), size, cw - 4 * k - 2 * pad,
                        4) for e in events]
    lh = size * 1.2
    need = {n: lh + 2 * pad for n in names}
    for e, lines in zip(events, texts):
        need[e[0]] = max(need[e[0]], lh * len(lines) + 2 * pad)
    top = margin + (34 * k if kill is not None else 0)
    y0, y = {}, top
    for n in names:
        y0[n] = y
        y += need[n] + 34 * k
    bottom = y
    c = Svg(W)
    for i, n in enumerate(names):
        h = need[n] + 34 * k
        c.rect(margin, y0[n], W - 2 * margin, h,
               fill=PALE if i % 2 == 0 else "#fff",
               stroke=LIGHT, sw=1 * k)
        c.text(margin + 8 * k, y0[n] + h / 2, clean(n), size,
               anchor="start", bold=True)

    def at(j: int) -> float:
        past = kill is not None and j >= kill
        return left + cw * j + (gap if past else 0)

    for j, (e, lines) in enumerate(zip(events, texts)):
        x, h = at(j), need[e[0]] + 34 * k
        bh = lh * len(lines) + 2 * pad
        yb = y0[e[0]] + (h - bh) / 2
        if len(e) > 2:
            th = need[e[2]] + 34 * k
            down = y0[e[2]] > y0[e[0]]
            ya = yb + bh if down else yb
            yt = y0[e[2]] + (8 * k if down else th - 8 * k)
            xm = x + cw / 2
            c.path(f"M{num(xm)},{num(ya)} V{num(yt)}",
                   stroke=BLACK, sw=2 * k)
            c.arrow(xm, yt + (10 * k if down else -10 * k), 0,
                    1 if down else -1, 14 * k)
        c.rect(x + 2 * k, yb, cw - 4 * k, bh, rx=6 * k,
               fill="#fff", stroke=BLACK, sw=1.8 * k)
        for i, line in enumerate(lines):
            c.text(x + cw / 2, yb + pad + lh * (i + 0.5), line,
                   size)
    if kill is not None:
        x = left + cw * kill + gap / 2
        c.path(f"M{num(x)},{num(top - 6 * k)} V{num(bottom)}",
               stroke=ACCENT, sw=5 * k)
        label = shorten(clean(kill_label), size, W / 2)
        half = text_width(label, size, bold=True) / 2
        xl = min(max(x, margin + half), W - margin - half)
        c.text(xl, margin + 10 * k, label, size, bold=True)
    c.rect(margin, top, W - 2 * margin, bottom - top,
           fill="none", stroke=GRAY, sw=1.5 * k)
    return c.render(bottom + margin)
