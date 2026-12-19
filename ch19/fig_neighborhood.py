"""Figure for 19.3: the neighborhood of hb-001 in the handbook graph.

Prints an SVG built from the real graph of s3_graph.py
(python fig_neighborhood.py > out.svg); every id comes from g.
"""
import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):
    from s3_graph import g

C = "hb-001"
cites = sorted(n for n in g.predecessors(C)
               if g[n][C]["relation"] == "cites"
               and g.nodes[n]["status"] == "current")
cited = sorted(g.successors(C))
sup = [n for n in g.predecessors(C)
       if g[n][C]["relation"] == "superseded_by"]

W, H = 800, 262
out = [f'<svg xmlns="http://www.w3.org/2000/svg" '
       f'viewBox="0 0 {W} {H}" '
       'font-family="Arial, Helvetica, sans-serif">',
       f'<rect width="{W}" height="{H}" fill="#fff"/>']


def box(x, y, w, h, title, rows, fill="#fff", stroke="#000", sw=2,
        dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
               f'rx="10" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="{sw}"{d}/>')
    if title:
        out.append(f'<text x="{x + w / 2:g}" y="{y + 32}" '
                   f'font-size="23" font-weight="bold" '
                   f'text-anchor="middle">{title}</text>')
    for i, row in enumerate(rows):
        out.append(f'<text x="{x + w / 2:g}" y="{y + 62 + 29 * i}" '
                   f'font-size="22" text-anchor="middle" '
                   f'fill="#333">{row}</text>')


def arrow(x1, y1, x2, y2, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
               f'stroke="#333" stroke-width="2.5"{d}/>')
    if x1 == x2:                           # vertical
        s = 1 if y2 > y1 else -1
        pts = f"{x2},{y2} {x2 - 8},{y2 - 14 * s} {x2 + 8},{y2 - 14 * s}"
    else:                                  # horizontal
        s = 1 if x2 > x1 else -1
        pts = f"{x2},{y2} {x2 - 14 * s},{y2 - 8} {x2 - 14 * s},{y2 + 8}"
    out.append(f'<polygon points="{pts}" fill="#333"/>')


def rows_of(ids, n):
    return [" ".join(ids[i:i + n]) for i in range(0, len(ids), n)]


box(10, 10, 280, 242, f"Cite {C} ({len(cites)})", rows_of(cites, 3))
box(330, 40, 140, 120, C, ["Returns", "policy"], fill="#eee",
    stroke="#1f6f8b", sw=4)
box(330, 196, 140, 56, "", [], dash="8 6")
out.append(f'<text x="400" y="232" font-size="23" font-weight="bold" '
           f'text-anchor="middle">{sup[0]}</text>')
box(510, 40, 280, 152, f"{C} cites ({len(cited)})", rows_of(cited, 3))
arrow(290, 100, 328, 100)
arrow(470, 100, 508, 100)
arrow(400, 196, 400, 162, dash="7 5")
out.append("</svg>")
print("\n".join(out))
