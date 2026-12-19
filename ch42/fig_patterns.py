"""Figure of 42.3: the five multi-agent patterns, one row each.

Hand-made in the house style with larch.draw.canvas: who calls whom,
who talks to the customer (thick outline), and what crosses each
border (the words on the arrows). Prints the SVG.
"""
from larch.draw.canvas import Svg, text_width

W, ROW, F = 800, 114, 21
svg = Svg(W)


def box(cx, cy, label, *, talks=False, code=False, pill=False):
    """A labeled box; returns (left, right, top, bottom)."""
    w, h = text_width(label, 22) + 26, 36
    fill = "#eee" if (code or pill) else "#fff"
    svg.rect(cx - w / 2, cy - h / 2, w, h, rx=h / 2 if pill else 6,
             fill=fill, sw=5 if talks else 2)
    svg.text(cx, cy, label, 22)
    return cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2


def line(x1, y1, x2, y2, *, back=False, gray=False, both=False):
    """An arrow from (x1, y1) to (x2, y2); dashed when back."""
    color = "#999" if gray else ("#333" if back else "#000")
    svg.path(f"M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}", stroke=color,
             dash="8 5" if back else None)
    svg.arrow(x2, y2, x2 - x1, y2 - y1, 12, fill=color)
    if both:
        svg.arrow(x1, y1, x1 - x2, y1 - y2, 12, fill=color)


def say(x, y, s, anchor="middle"):
    svg.text(x, y, s, F, anchor=anchor, fill="#333")


def row(i, title):
    top = i * ROW
    if i:
        svg.path(f"M10,{top} L790,{top}", stroke="#ccc", sw=1.5)
    svg.text(14, top + ROW / 2, title, 22, anchor="start", bold=True)
    return top + ROW / 2


# 1. Subagents: the main agent calls a subagent like a tool
y = row(0, "Subagents")
c = box(272, y, "customer", pill=True)
m = box(440, y, "main agent", talks=True)
s = box(690, y, "subagent")
line(c[1], y, m[0], y, both=True)
line(m[1], y - 9, s[0], y - 9)
say((m[1] + s[0]) / 2, y - 30, "task")
line(s[0], y + 9, m[1], y + 9, back=True)
say((m[1] + s[0]) / 2, y + 32, "result")

# 2. Handoffs: the conversation moves to another agent
y = row(1, "Handoffs")
c = box(272, y, "customer", pill=True)
a = box(440, y - 28, "orders")
b = box(440, y + 28, "refunds", talks=True)
line(c[1], y - 12, a[0], y - 28, gray=True)
line(c[1], y + 12, b[0], y + 28, both=True)
line(440, a[3], 440, b[2])
say(472, y, "transfer: messages, state", anchor="start")

# 3. Skills: one agent loads instructions when it needs them
y = row(2, "Skills")
c = box(272, y, "customer", pill=True)
m = box(440, y, "agent", talks=True)
s = box(690, y, "skill texts", code=True)
line(c[1], y, m[0], y, both=True)
line(m[1], y - 9, s[0], y - 9)
say((m[1] + s[0]) / 2, y - 30, "load_skill")
line(s[0], y + 9, m[1], y + 9, back=True)
say((m[1] + s[0]) / 2, y + 32, "its text")

# 4. Routers: a classification step picks the specialist
y = row(3, "Routers")
c = box(272, y, "customer", pill=True)
r = box(440, y, "classify", code=True)
a = box(690, y - 24, "orders", talks=True)
b = box(690, y + 24, "catalog")
line(c[1], y, r[0], y)
line(r[1], y - 8, a[0], y - 24)
line(r[1], y + 8, b[0], y + 24, gray=True)
say(548, y - 39, "label + question")
svg.path(f"M{a[1]:.1f},{y - 24} C790,{y - 24} 790,{y + 47} 700,"
         f"{y + 50} L300,{y + 50} C272,{y + 50} 272,{y + 36} 272,"
         f"{c[3] + 12:.1f}", stroke="#333", dash="8 5")
svg.arrow(272, c[3], 0, -1, 12, fill="#333")
say(440, y + 37, "answer")

# 5. Custom workflow: a graph with agents and code as nodes
y = row(4, "Custom")
svg.text(14, y + 26, "workflow", 22, anchor="start", bold=True)
p = box(300, y, "code", code=True)
m = box(480, y, "agent")
q = box(660, y, "code", code=True)
line(p[1], y, m[0], y)
line(m[1], y, q[0], y)
say((p[1] + m[0]) / 2, y - 26, "state")
say((m[1] + q[0]) / 2, y - 26, "state")
say(480, y + 40, "the graph fixes the order")

print(svg.render(5 * ROW), end="")
