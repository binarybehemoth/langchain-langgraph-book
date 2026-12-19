"""Figure of 33.6: the five workflow patterns as five small graphs.

A hand-made diagram in the house style (the graphs of the listings
of 33.6, simplified to their shape). Prints the SVG.
"""
W = 800
out: list[str] = []
FONT = 21


def text(x, y, s, size=FONT, anchor="middle", bold=False, fill="#000"):
    b = ' font-weight="bold"' if bold else ""
    f = "" if fill == "#000" else f' fill="{fill}"'
    out.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" '
               f'text-anchor="{anchor}"{b}{f}>{s}</text>')


def box(cx, cy, label, pill=False):
    w = len(label) * 11.2 + 22
    h = 34
    rx = h / 2 if pill else 7
    fill = "#eee" if pill else "#fff"
    out.append(f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" '
               f'width="{w:.1f}" height="{h}" rx="{rx:.1f}" '
               f'fill="{fill}" stroke="#000" stroke-width="2"/>')
    text(cx, cy + 7, label, bold=pill)
    return cx - w / 2, cx + w / 2


def arrow(x1, y1, x2, y2, dashed=False, label=None, dy=-8):
    dash = ' stroke-dasharray="8 5"' if dashed else ""
    color = "#333" if dashed else "#000"
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    bx, by = x2 - 11 * math.cos(ang), y2 - 11 * math.sin(ang)
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" '
               f'y2="{by:.1f}" stroke="{color}" stroke-width="2"{dash}/>')
    px, py = -math.sin(ang) * 5.5, math.cos(ang) * 5.5
    out.append(f'<polygon points="{x2:.1f},{y2:.1f} {bx + px:.1f},'
               f'{by + py:.1f} {bx - px:.1f},{by - py:.1f}" '
               f'fill="{color}"/>')
    if label:
        text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, fill="#333")


def name(y, first, second=None):
    if second:
        text(14, y - 4, first, 22, "start", True)
        text(14, y + 22, second, 22, "start", True)
    else:
        text(14, y + 8, first, 22, "start", True)


def stack(cx, cy, labels):
    return [box(cx, cy + 38 * (i - 1), s) for i, s in enumerate(labels)]


# 1 prompt chaining: draft -> gate -> polish, gate -> END
y = 64
name(y, "Prompt chaining")
_, r1 = box(300, y, "draft")
l2, r2 = box(420, y, "gate")
arrow(r1, y, l2, y)
l3, r3 = box(600, y, "polish")
arrow(r2, y, l3, y, dashed=True, label="fix")
box(745, y, "END", pill=True)
arrow(r3, y, 711, y)
out.append(f'<path d="M420,{y - 17} C420,{y - 50} 745,{y - 50} '
           f'745,{y - 28}" fill="none" stroke="#333" stroke-width="2" '
           f'stroke-dasharray="8 5"/>')
out.append(f'<polygon points="745,{y - 17} 739.5,{y - 29} '
           f'750.5,{y - 29}" fill="#333"/>')
out.append(f'<rect x="560" y="{y - 60}" width="50" height="24" '
           f'fill="#fff"/>')
text(585, y - 41, "pass", fill="#333")

# 2 routing: route -> one of three desks
y = 172
out.append(f'<line x1="10" y1="{y - 70}" x2="790" y2="{y - 70}" '
           f'stroke="#ccc" stroke-width="1.5"/>')
name(y, "Routing")
_, r1 = box(300, y, "route")
for (lx, _), dy in zip(stack(520, y, ["billing", "shipping",
                                      "returns"]), (-38, 0, 38)):
    arrow(r1, y, lx, y + dy, dashed=True)

# 3 parallelization: START -> three -> merge
y = 300
out.append(f'<line x1="10" y1="{y - 70}" x2="790" y2="{y - 70}" '
           f'stroke="#ccc" stroke-width="1.5"/>')
name(y, "Parallelization")
_, r1 = box(300, y, "START", pill=True)
l5, _ = box(690, y, "merge")
for (lx, rx), dy in zip(stack(500, y, ["order", "urgency", "mood"]),
                        (-38, 0, 38)):
    arrow(r1, y, lx, y + dy)
    arrow(rx, y + dy, l5, y)

# 4 orchestrator and workers: plan -> Send x n -> join
y = 428
out.append(f'<line x1="10" y1="{y - 70}" x2="790" y2="{y - 70}" '
           f'stroke="#ccc" stroke-width="1.5"/>')
name(y, "Orchestrator", "and workers")
_, r1 = box(300, y, "plan")
l5, _ = box(690, y, "join")
for (lx, rx), dy in zip(stack(500, y, ["worker 1", "worker 2",
                                       "worker n"]), (-38, 0, 38)):
    arrow(r1, y, lx, y + dy, dashed=True)
    arrow(rx, y + dy, l5, y)
text(390, y - 30, "Send", fill="#333")

# 5 evaluator and optimizer: write -> gate, gate -> write, gate -> END
y = 562
out.append(f'<line x1="10" y1="{y - 70}" x2="790" y2="{y - 70}" '
           f'stroke="#ccc" stroke-width="1.5"/>')
name(y, "Evaluator", "and optimizer")
l1, r1 = box(330, y, "write")
l2, r2 = box(500, y, "gate")
arrow(r1, y, l2, y)
out.append(f'<path d="M500,{y - 17} C500,{y - 58} 330,{y - 58} '
           f'330,{y - 28}" fill="none" stroke="#333" stroke-width="2" '
           f'stroke-dasharray="8 5"/>')
out.append(f'<polygon points="330,{y - 17} 324.5,{y - 29} '
           f'335.5,{y - 29}" fill="#333"/>')
text(415, y - 52, "revise", fill="#333")
l4, _ = box(690, y, "END", pill=True)
arrow(r2, y, l4, y, dashed=True, label="pass")

H = 600
print(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
      f'font-family="Arial, Helvetica, sans-serif">')
print(f'<rect width="{W}" height="{H}" fill="#fff"/>')
print("\n".join(out))
print("</svg>")
