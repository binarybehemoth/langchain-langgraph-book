"""Draw a compiled LangGraph graph as an SVG figure.

The layout is layered, top to bottom, in five steps:

1. A depth-first walk from START marks the edges that go back
   up (loops); the rest of the graph is then acyclic.
2. Each node goes on layer "longest path from START"; an edge
   that skips layers gets invisible waypoints ("dummies").
3. Nodes inside a layer are sorted by the mean position of
   their neighbors, sweeping down and up, keeping the order
   with the fewest edge crossings.
4. x positions: each node moves toward the mean x of its
   neighbors without overlapping the nodes beside it.
5. Back edges run round the side in lanes of their own.

If the result is wider than the figure, labels wrap onto more
lines, then crowded layers split into two rows. The font never
shrinks below the minimum of the house style.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from larch.draw.canvas import (
    ACCENT,
    BLACK,
    DARK,
    GRAY,
    MID,
    LIGHT,
    PALE,
    Svg,
    clean,
    min_font,
    num,
    text_width,
    wrap,
)

START, END = "__start__", "__end__"


@dataclass
class _Node:
    id: str
    lines: list[str]
    kind: str = "node"  # node, start, end or dummy
    name: str = ""
    group: str = ""     # subgraph prefix, "" if none
    w: float = 0.0
    h: float = 0.0
    x: float = 0.0      # center
    y: float = 0.0      # top

    @property
    def left(self) -> float:
        return self.x - self.w / 2

    @property
    def right(self) -> float:
        return self.x + self.w / 2

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class _Edge:
    src: str
    dst: str
    label: str = ""
    dashed: bool = False


def read_graph(
    graph: Any, xray: bool | int = False
) -> tuple[list[tuple[str, str]], list[_Edge]]:
    """(node id, name) pairs and merged edges of a graph."""
    g = graph.get_graph(xray=xray) if hasattr(
        graph, "get_graph") else graph
    nodes = [(key, str(getattr(n, "name", key)))
             for key, n in g.nodes.items()]
    merged: dict[tuple[str, str], _Edge] = {}
    for e in g.edges:
        label = clean(e.data) if e.data is not None else ""
        old = merged.get((e.source, e.target))
        if old is None:
            merged[(e.source, e.target)] = _Edge(
                e.source, e.target, label, bool(e.conditional))
            continue
        if label and label not in old.label.split(" / "):
            old.label = f"{old.label} / {label}".strip(" /")
        old.dashed = old.dashed or bool(e.conditional)
    return nodes, list(merged.values())


def _bezier(p: list[tuple[float, float]],
            t: float) -> tuple[float, float]:
    s = 1 - t
    c = (s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3)
    return (sum(w * q[0] for w, q in zip(c, p)),
            sum(w * q[1] for w, q in zip(c, p)))


def _rounded(points: list[tuple[float, float]], r: float) -> str:
    """Path through orthogonal points with rounded corners."""
    d = f"M{num(points[0][0])},{num(points[0][1])}"
    for (ax, ay), (bx, by), (cx, cy) in zip(
            points, points[1:], points[2:]):
        r1 = min(r, math.hypot(bx - ax, by - ay) / 2,
                 math.hypot(cx - bx, cy - by) / 2)
        ux = (bx - ax) / (math.hypot(bx - ax, by - ay) or 1)
        uy = (by - ay) / (math.hypot(bx - ax, by - ay) or 1)
        vx = (cx - bx) / (math.hypot(cx - bx, cy - by) or 1)
        vy = (cy - by) / (math.hypot(cx - bx, cy - by) or 1)
        d += (f" L{num(bx - ux * r1)},{num(by - uy * r1)}"
              f" Q{num(bx)},{num(by)} "
              f"{num(bx + vx * r1)},{num(by + vy * r1)}")
    return d + f" L{num(points[-1][0])},{num(points[-1][1])}"


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
            and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])


class _Plan:
    """The layout of one graph at one font size."""

    def __init__(self, nodes: list[tuple[str, str]],
                 edges: list[_Edge], width: float, font: int,
                 label_w: float, highlight: set[str],
                 title_h: float = 0.0) -> None:
        self.W = width
        self.k = k = width / 800
        self.font = font
        self.title_h = title_h
        self.small = min_font(width)
        self.edges = [e for e in edges if e.src != e.dst]
        self.loops = [e for e in edges if e.src == e.dst]
        self.highlight = highlight
        self.margin = 14 * k
        self.nodes: dict[str, _Node] = {}
        for key, name in nodes:
            self.nodes[key] = self._box(key, name, label_w)
        self.ids = [key for key, _ in nodes]
        self.pre: dict[str, int] = {}
        self.back = self._back_edges()
        self.layer = self._layers()

    # --- nodes, loops and layers --------------------------------

    def _box(self, key: str, name: str, label_w: float) -> _Node:
        k, f = self.k, self.font
        if key in (START, END):
            text = "START" if key == START else "END"
            node = _Node(key, [text], key.strip("_"), text)
            node.w = max(110 * k,
                         text_width(text, f, True) + 44 * k)
        else:
            lines = wrap(clean(name) or clean(key), f, label_w)
            node = _Node(key, lines, "node", name)
            node.w = max(90 * k, max(
                text_width(x, f) for x in lines) + 32 * k)
            if ":" in key:
                node.group = key.rsplit(":", 1)[0]
        node.h = len(node.lines) * f * 1.2 + 20 * k
        return node

    def _back_edges(self) -> set[tuple[str, str]]:
        out: dict[str, list[str]] = {v: [] for v in self.nodes}
        for e in self.edges:
            out[e.src].append(e.dst)
        state: dict[str, int] = {}  # 1 on the path, 2 finished
        back: set[tuple[str, str]] = set()

        def visit(v: str) -> None:
            state[v] = 1
            self.pre[v] = len(self.pre)
            for w in out[v]:
                if state.get(w) == 1:
                    back.add((v, w))
                elif w not in state:
                    visit(w)
            state[v] = 2

        first = [START] if START in self.nodes else []
        for v in first + self.ids:
            if v not in state:
                visit(v)
        return back

    def _layers(self) -> dict[str, int]:
        preds: dict[str, list[str]] = {v: [] for v in self.nodes}
        for e in self.edges:
            if (e.src, e.dst) not in self.back:
                preds[e.dst].append(e.src)
        layer: dict[str, int] = {}

        def depth(v: str) -> int:
            if v not in layer:
                layer[v] = max((depth(u) + 1 for u in preds[v]),
                               default=0)
            return layer[v]

        for v in self.ids:
            depth(v)
        return layer

    def split_widest(self) -> bool:
        """Move half of the widest layer to a new row below."""
        rows = self.rows
        real = [[v for v in r if self.all[v].kind != "dummy"]
                for r in rows]
        width = [self._row_width(r) for r in rows]
        choices = [L for L in range(len(rows))
                   if len(real[L]) > 1]
        if not choices:
            return False
        L = max(choices, key=lambda i: (width[i], -i))
        moved = set(real[L][(len(real[L]) + 1) // 2:])
        for v in self.layer:
            if v in moved:
                self.layer[v] = L + 1
            elif self.layer[v] > L:
                self.layer[v] += 1
        return True

    # --- arranging --------------------------------------------

    def arrange(self, centered: bool = False) -> None:
        self._dummies()
        self._order()
        self._place_x(centered)
        self._push_out_of_frames()
        self._lanes()
        self._place_y()

    def _dummies(self) -> None:
        k = self.k
        self.all = dict(self.nodes)
        self.lay = dict(self.layer)
        self.chain: dict[tuple[str, str], list[str]] = {}
        for e in self.edges:
            if (e.src, e.dst) in self.back:
                continue
            ids = [e.src]
            a, b = self.layer[e.src], self.layer[e.dst]
            for L in range(a + 1, b):
                d = f"\0{e.src}\0{e.dst}\0{L}"
                same = self.nodes[e.src].group == self.nodes[
                    e.dst].group
                group = self.nodes[e.src].group if same else ""
                self.all[d] = _Node(d, [], "dummy", group=group,
                                    w=14 * k)
                self.lay[d] = L
                ids.append(d)
            self.chain[(e.src, e.dst)] = ids + [e.dst]
        self.up: dict[str, list[str]] = {v: [] for v in self.all}
        self.down: dict[str, list[str]] = {
            v: [] for v in self.all}
        for ids in self.chain.values():
            for p, q in zip(ids, ids[1:]):
                self.down[p].append(q)
                self.up[q].append(p)

    def _grouped(self, row: list[str]) -> list[str]:
        """Keep the members of each subgraph side by side."""
        out: list[str] = []
        for v in row:
            g = self.all[v].group
            spots = [i for i, u in enumerate(out)
                     if g and self.all[u].group == g]
            out.insert(spots[-1] + 1 if spots else len(out), v)
        return out

    def _sorted(self, row: list[str], ref: list[str],
                nbrs: dict[str, list[str]]) -> list[str]:
        pos = {v: i for i, v in enumerate(ref)}

        def key(item: tuple[int, str]) -> tuple[float, int]:
            i, v = item
            near = [pos[u] for u in nbrs[v] if u in pos]
            return (sum(near) / len(near) if near else i, i)

        return self._grouped([v for _, v in sorted(
            enumerate(row), key=key)])

    def _crossings(self, rows: list[list[str]]) -> int:
        total = 0
        for top, low in zip(rows, rows[1:]):
            pos = {v: i for i, v in enumerate(low)}
            pairs = [(i, pos[q]) for i, p in enumerate(top)
                     for q in self.down[p]]
            total += sum(1 for a in range(len(pairs))
                         for b in range(a)
                         if (pairs[a][0] - pairs[b][0])
                         * (pairs[a][1] - pairs[b][1]) < 0)
        return total

    def _order(self) -> None:
        n = max(self.lay.values()) + 1
        start = {v: float(self.pre.get(v, 0)) for v in self.all}
        for (src, _), ids in self.chain.items():
            for d in ids[1:-1]:
                start[d] = self.pre.get(src, 0) + 0.5
        rows: list[list[str]] = [[] for _ in range(n)]
        for v in self.all:
            rows[self.lay[v]].append(v)
        rows = [self._grouped(sorted(
            r, key=lambda v: (start[v], v))) for r in rows]
        best, best_rows = self._crossings(rows), [list(r)
                                                  for r in rows]
        for _ in range(6):
            for L in range(1, n):
                rows[L] = self._sorted(rows[L], rows[L - 1],
                                       self.up)
            for L in range(n - 2, -1, -1):
                rows[L] = self._sorted(rows[L], rows[L + 1],
                                       self.down)
            score = self._crossings(rows)
            if score < best:
                best, best_rows = score, [list(r) for r in rows]
        self.rows = best_rows

    def _gap(self, a: str, b: str) -> float:
        dummy = "dummy" in (self.all[a].kind, self.all[b].kind)
        return (16 if dummy else 36) * self.k

    def _row_width(self, row: list[str]) -> float:
        return sum(self.all[v].w for v in row) + sum(
            self._gap(a, b) for a, b in zip(row, row[1:]))

    def _fit_row(self, row: list[str], want: list[float]) -> None:
        """Closest x to `want`, in order, without overlaps."""
        offset = [0.0]
        for a, b in zip(row, row[1:]):
            offset.append(offset[-1] + (self.all[a].w + self.all[
                b].w) / 2 + self._gap(a, b))
        blocks: list[list[float]] = []  # [sum, count]
        for w, o in zip(want, offset):
            blocks.append([w - o, 1.0])
            while len(blocks) > 1 and (
                    blocks[-2][0] / blocks[-2][1]
                    > blocks[-1][0] / blocks[-1][1]):
                s, c = blocks.pop()
                blocks[-1][0] += s
                blocks[-1][1] += c
        fitted = [s / c for s, c in blocks
                  for _ in range(int(c))]
        for v, f, o in zip(row, fitted, offset):
            self.all[v].x = f + o

    def _place_x(self, centered: bool) -> None:
        for row in self.rows:
            self._fit_row(row, [0.0] * len(row))
            first, last = self.all[row[0]], self.all[row[-1]]
            mid = (first.left + last.right) / 2
            for v in row:
                self.all[v].x -= mid
        if centered:
            return

        def mean(v: str, nbrs: list[str]) -> float:
            if not nbrs:
                return self.all[v].x
            return sum(self.all[u].x for u in nbrs) / len(nbrs)

        n = len(self.rows)
        for _ in range(8):  # sweep down, then up
            for L in range(1, n):
                row = self.rows[L]
                self._fit_row(row, [mean(v, self.up[v])
                                    for v in row])
            for L in range(n - 2, -1, -1):
                row = self.rows[L]
                self._fit_row(row, [mean(v, self.down[v])
                                    for v in row])
        for row in self.rows:
            self._fit_row(row, [mean(v, self.up[v] + self.down[v])
                                for v in row])

    # --- subgraph frames ----------------------------------------

    def _frame_names(self) -> list[str]:
        names = set()
        for node in self.nodes.values():
            parts = node.group.split(":") if node.group else []
            for i in range(1, len(parts) + 1):
                names.add(":".join(parts[:i]))
        return sorted(names, key=lambda g: (-g.count(":"), g))

    def _frame_box(self, g: str) -> tuple[float, float, int, int]:
        """Left, right, first layer, last layer of a frame.

        The frame's name sits in a column of its own on the left,
        where no edge enters, beside the first row of members.
        """
        k = self.k
        inner = [n for n in self.all.values()
                 if n.group == g or n.group.startswith(g + ":")]
        lefts = [n.left for n in inner]
        rights = [n.right for n in inner]
        for h in self._frame_names():
            if h.startswith(g + ":"):
                left, right, _, _ = self._frame_box(h)
                lefts.append(left)
                rights.append(right)
        label = text_width(g.rsplit(":", 1)[-1], self.small)
        layers = [self.lay[n.id] for n in inner]
        return (min(lefts) - 26 * k - label,
                max(rights) + 14 * k, min(layers), max(layers))

    def _push_out_of_frames(self) -> None:
        k = self.k
        for g in self._frame_names():
            left, right, lo, hi = self._frame_box(g)
            mid = (left + right) / 2
            for L in range(lo, hi + 1):
                row = self.rows[L]
                for i, v in enumerate(row):
                    node = self.all[v]
                    if node.group == g or node.group.startswith(
                            g + ":"):
                        continue
                    edge = left - 12 * k
                    if node.x < mid and node.right > edge:
                        shift = node.right - edge
                        for u in row[:i + 1]:
                            self.all[u].x -= shift
                    elif node.x >= mid and node.left < (
                            right + 12 * k):
                        shift = right + 12 * k - node.left
                        for u in row[i:]:
                            self.all[u].x += shift

    # --- vertical positions -------------------------------------

    def _place_y(self) -> None:
        k, n = self.k, len(self.rows)
        # space above each layer, and below the last one
        gap = [0.0] + [64 * k] * (n - 1) + [0.0]
        for e in self.edges:
            ids = self.chain.get((e.src, e.dst))
            if e.label and ids:
                gap[self.lay[ids[1]]] = 100 * k
        for lane in self.lanes:  # routed through the outer gaps
            if not lane["u_side"] and lane["hi"] == n - 1:
                gap[n] = max(gap[n], 44 * k)
            if not lane["v_side"] and lane["lo"] == 0:
                gap[0] = max(gap[0], 44 * k)
        self.frame_pad = 14 * k
        for g in self._frame_names():
            _, _, lo, hi = self._frame_box(g)
            gap[lo] += self.frame_pad + 4 * k
            gap[hi + 1] += self.frame_pad + 4 * k
        self.gap = gap
        y = self.margin + self.title_h
        self.ytop, self.ybot = [], []
        for L, row in enumerate(self.rows):
            y += gap[L]
            h = max([self.all[v].h for v in row
                     if self.all[v].kind != "dummy"],
                    default=30 * k)
            for v in row:
                node = self.all[v]
                if node.kind == "dummy":
                    node.y, node.h = y, h
                else:
                    node.y = y + (h - node.h) / 2
            self.ytop.append(y)
            self.ybot.append(y + h)
            y += h
        self.height = y + gap[n] + self.margin

    # --- back edges -------------------------------------------

    def _extreme(self, v: str, side: int) -> bool:
        row = self.rows[self.lay[v]]
        return row.index(v) == (len(row) - 1 if side > 0 else 0)

    def _lanes(self) -> None:
        k = self.k
        self.lanes: list[dict[str, Any]] = []
        center = sum(n.x for n in self.nodes.values()) / max(
            1, len(self.nodes))
        backs = [e for e in self.edges if (e.src, e.dst)
                 in self.back]
        backs.sort(key=lambda e: (
            self.lay[e.src] - self.lay[e.dst], self.pre[e.src]))
        for e in backs:
            u, v = e.src, e.dst
            cost = {s: (not self._extreme(u, s))
                    + (not self._extreme(v, s)) for s in (1, -1)}
            mid = (self.all[u].x + self.all[v].x) / 2
            side = 1 if (cost[1], mid < center) <= (
                cost[-1], mid >= center) else -1
            lo, hi = self.lay[v], self.lay[u]
            nodes = [self.all[x] for L in range(lo, hi + 1)
                     for x in self.rows[L]]
            edge = (max(n.right for n in nodes) if side > 0
                    else min(n.left for n in nodes))
            x = edge + side * 30 * k
            for lane in self.lanes:
                if lane["side"] == side and not (
                        lane["hi"] < lo or hi < lane["lo"]):
                    outer = lane["outer"] + side * 16 * k
                    x = (max(x, outer) if side > 0
                         else min(x, outer))
            label_w = text_width(e.label, self.small) + 10 * k
            if not e.label:
                label_w = 0.0
            outer = x + side * (6 * k + label_w)
            self.lanes.append({
                "edge": e, "side": side, "x": x,
                "lo": lo, "hi": hi,
                "outer": outer, "u_side": self._extreme(u, side),
                "v_side": self._extreme(v, side)})

    def extent(self) -> tuple[float, float]:
        """Leftmost and rightmost x of everything drawn."""
        lefts = [n.left for n in self.all.values()]
        rights = [n.right for n in self.all.values()]
        for lane in self.lanes:
            (rights if lane["side"] > 0 else lefts).append(
                lane["outer"])
        for e in self.loops:
            node = self.all[e.src]
            rights.append(node.right + 36 * self.k + (
                text_width(e.label, self.small) + 16 * self.k
                if e.label else 0))
        for g in self._frame_names():
            left, right, _, _ = self._frame_box(g)
            lefts.append(left)
            rights.append(right)
        return min(lefts), max(rights)

    def fits(self) -> bool:
        left, right = self.extent()
        return right - left <= self.W - 2 * self.margin

    # --- drawing ----------------------------------------------

    def draw(self, title: str | None) -> str:
        left, right = self.extent()
        dx = self.W / 2 - (left + right) / 2
        for node in self.all.values():
            node.x += dx
        for lane in self.lanes:
            lane["x"] += dx
            lane["outer"] += dx
        c = Svg(self.W)
        self.boxes = [(n.left, n.y, n.w, n.h)
                      for n in self.nodes.values()]
        self.labels: list[tuple[float, float, float, float]] = []
        if title:
            size = max(self.small, round(0.0325 * self.W))
            c.text(self.W / 2, self.margin + size * 0.7,
                   clean(title), size, bold=True)
        self._draw_frames(c)
        self._draw_edges(c)
        self._draw_back_edges(c)
        self._draw_nodes(c)
        for x, y, text, anchor in self.pending:
            self._label(c, x, y, text, anchor)
        return c.render(self.height)

    def _draw_frames(self, c: Svg) -> None:
        k = self.k
        names = self._frame_names()
        boxes = {g: self._frame_box(g) for g in names}
        for g in sorted(names, key=lambda s: (s.count(":"), s)):
            left, right, lo, hi = boxes[g]
            inside = [h for h in names
                      if h == g or h.startswith(g + ":")]
            n_top = sum(1 for h in inside if boxes[h][2] == lo)
            n_low = sum(1 for h in inside if boxes[h][3] == hi)
            top = self.ytop[lo] - n_top * self.frame_pad
            bottom = self.ybot[hi] + n_low * self.frame_pad
            c.rect(left, top, right - left, bottom - top,
                   rx=12 * k, fill="none", stroke=GRAY,
                   sw=2 * k, dash=f"{num(8 * k)} {num(6 * k)}")
            middle = (self.ytop[lo] + self.ybot[lo]) / 2
            c.text(left + 12 * k, middle,
                   clean(g.rsplit(":", 1)[-1]), self.small,
                   anchor="start", fill=MID)

    def _ports(self) -> dict[Any, tuple[float, float]]:
        """x where each forward edge leaves and enters a node."""
        outs: dict[str, list[tuple[str, str]]] = {}
        ins: dict[str, list[tuple[str, str]]] = {}
        for key, ids in self.chain.items():
            outs.setdefault(ids[0], []).append(key)
            ins.setdefault(ids[-1], []).append(key)
        x_out: dict[tuple[str, str], float] = {}
        x_in: dict[tuple[str, str], float] = {}
        for table, store, nxt in ((outs, x_out, 1),
                                  (ins, x_in, -2)):
            for v, keys in table.items():
                node = self.all[v]
                keys.sort(key=lambda key: (
                    self.all[self.chain[key][nxt]].x, key))
                span = min(26 * self.k * (len(keys) - 1),
                           node.w * 0.6)
                for i, key in enumerate(keys):
                    step = span / (len(keys) - 1) if len(
                        keys) > 1 else 0
                    store[key] = node.x - span / 2 + i * step
        return {key: (x_out[key], x_in[key])
                for key in self.chain}

    def _draw_edges(self, c: Svg) -> None:
        k = self.k
        arrow = 13 * k
        self.pending: list[tuple[float, float, str, str]] = []
        ports = self._ports()
        for e in self.edges:
            ids = self.chain.get((e.src, e.dst))
            if ids is None:
                continue
            x0, x1 = ports[(e.src, e.dst)]
            pts = [(x0, self.all[ids[0]].bottom)]
            for d in ids[1:-1]:
                node = self.all[d]
                pts += [(node.x, node.y), (node.x, node.bottom)]
            end = self.all[ids[-1]]
            pts.append((x1, end.y - arrow * 0.8))
            d = f"M{num(pts[0][0])},{num(pts[0][1])}"
            for i in range(0, len(pts) - 1, 2):
                (ax, ay), (bx, by) = pts[i], pts[i + 1]
                ym = (ay + by) / 2
                d += (f" C{num(ax)},{num(ym)} {num(bx)},{num(ym)}"
                      f" {num(bx)},{num(by)}")
                if i + 2 < len(pts):
                    nx, ny = pts[i + 2]
                    d += f" L{num(nx)},{num(ny)}"
            style = self._style(e)
            c.path(d, **style)
            c.arrow(x1, end.y, 0, 1, arrow, fill=style["stroke"])
            if e.label:
                (ax, ay), (bx, by) = pts[0], pts[1]
                ym = (ay + by) / 2
                curve = [(ax, ay), (ax, ym), (bx, ym), (bx, by)]
                self._queue_label(curve, e.label)

    def _style(self, e: _Edge) -> dict[str, Any]:
        k = self.k
        if e.dashed:
            return {"stroke": DARK, "sw": 2.2 * k,
                    "dash": f"{num(9 * k)} {num(6 * k)}"}
        return {"stroke": BLACK, "sw": 2.2 * k}

    def _queue_label(self, curve: list[tuple[float, float]],
                     text: str) -> None:
        k = self.k
        w = text_width(text, self.small) + 12 * k
        h = self.small * 1.25
        spots = (0.5, 0.36, 0.64, 0.25, 0.75)
        boxes = self.boxes + self.labels
        chosen = None
        for t in spots:
            x, y = _bezier(curve, t)
            x = min(max(x, w / 2 + 2 * k), self.W - w / 2 - 2 * k)
            box = (x - w / 2, y - h / 2, w, h)
            if not any(_overlap(box, b) for b in boxes):
                chosen = (x, y, box)
                break
        if chosen is None:
            x, y = _bezier(curve, 0.5)
            x = min(max(x, w / 2 + 2 * k), self.W - w / 2 - 2 * k)
            chosen = (x, y, (x - w / 2, y - h / 2, w, h))
        self.labels.append(chosen[2])
        self.pending.append((chosen[0], chosen[1], text,
                             "middle"))

    def _label(self, c: Svg, x: float, y: float, text: str,
               anchor: str) -> None:
        k = self.k
        w = text_width(text, self.small) + 12 * k
        h = self.small * 1.25
        left = {"middle": x - w / 2, "start": x - 6 * k,
                "end": x - w + 6 * k}[anchor]
        c.rect(left, y - h / 2, w, h, fill="#fff", stroke=None)
        c.text(x, y, text, self.small, anchor=anchor, fill=DARK)

    def _draw_back_edges(self, c: Svg) -> None:
        k = self.k
        arrow = 13 * k
        used: dict[tuple[str, int], int] = {}
        for lane in self.lanes:
            e, s, x = lane["edge"], lane["side"], lane["x"]
            u, v = self.all[e.src], self.all[e.dst]
            if lane["u_side"]:
                n = used.get((u.id, s), 0)
                used[(u.id, s)] = n + 1
                y0 = u.cy + 8 * k + n * 10 * k
                x0 = u.right if s > 0 else u.left
                pts = [(x0, y0), (x, y0)]
            else:
                px = u.x + s * min(u.w / 4, 24 * k)
                yg = self.ybot[self.lay[u.id]] + self.gap[
                    self.lay[u.id] + 1] / 2
                pts = [(px, u.bottom), (px, yg), (x, yg)]
            if lane["v_side"]:
                n = used.get((v.id, s), 0)
                used[(v.id, s)] = n + 1
                y1 = v.cy - 8 * k - n * 10 * k
                tip = (v.right if s > 0 else v.left, y1)
                pts += [(x, y1), (tip[0] + s * arrow * 0.8, y1)]
                direction = (-s, 0)
            else:
                px = v.x + s * min(v.w / 4, 24 * k)
                L = self.lay[v.id]
                yg = self.ytop[L] - self.gap[L] / 2 if L else (
                    v.y - 10 * k)
                tip = (px, v.y)
                pts += [(x, yg), (px, yg),
                        (px, v.y - arrow * 0.8)]
                direction = (0, 1)
            style = self._style(e)
            c.path(_rounded(pts, 12 * k), **style)
            c.arrow(tip[0], tip[1], direction[0], direction[1],
                    arrow, fill=style["stroke"])
            if e.label:
                ys = [p[1] for p in pts if abs(p[0] - x) < 0.01]
                ym = (min(ys) + max(ys)) / 2
                self.pending.append((
                    x + s * 8 * k, ym, e.label,
                    "start" if s > 0 else "end"))
        for e in self.loops:
            node = self.all[e.src]
            x = node.right + 32 * k
            a, b = node.cy + node.h / 4, node.cy - node.h / 4
            pts = [(node.right, a), (x, a), (x, b),
                   (node.right + arrow * 0.8, b)]
            style = self._style(e)
            c.path(_rounded(pts, 10 * k), **style)
            c.arrow(node.right, b, -1, 0, arrow,
                    fill=style["stroke"])
            if e.label:
                self.pending.append((x + 8 * k, node.cy, e.label,
                                     "start"))

    def _draw_nodes(self, c: Svg) -> None:
        k, f = self.k, self.font
        for node in self.nodes.values():
            lit = (node.id in self.highlight
                   or node.name in self.highlight)
            pill = node.kind in ("start", "end")
            fill = LIGHT if lit else (PALE if pill else "#fff")
            stroke = ACCENT if lit else (DARK if pill else BLACK)
            c.rect(node.left, node.y, node.w, node.h,
                   rx=node.h / 2 if pill else 9 * k, fill=fill,
                   stroke=stroke, sw=(5 if lit else 2) * k)
            top = node.cy - (len(node.lines) - 1) * f * 0.6
            for i, line in enumerate(node.lines):
                c.text(node.x, top + i * f * 1.2, line, f,
                       bold=pill)


def svg(
    graph: Any,
    *,
    width: int = 800,
    xray: bool | int = False,
    highlight: Any = (),
    title: str | None = None,
) -> str:
    """SVG of a compiled LangGraph graph (or of get_graph()).

    width:     viewBox width; fonts are at least 0.026 * width
    xray:      show the nodes inside subgraphs, in frames
    highlight: node ids or names to draw thick and shaded
    title:     optional title above the graph
    """
    nodes, edges = read_graph(graph, xray)
    lit = {highlight} if isinstance(highlight, str) else set(
        highlight)
    small = min_font(width)
    title_h = round(0.0325 * width) * 1.6 if title else 0.0
    attempts = [(max(small, round(0.03 * width)), 0.40),
                (small, 0.30), (small, 0.22)]
    plan = None
    for font, frac in attempts:
        for centered in (False, True):
            plan = _Plan(nodes, edges, width, font, frac * width,
                         lit, title_h)
            plan.arrange(centered)
            if plan.fits():
                return plan.draw(title)
    assert plan is not None
    for _ in range(len(nodes)):
        if plan.fits() or not plan.split_widest():
            break
        plan.arrange(centered=True)
    return plan.draw(title)
