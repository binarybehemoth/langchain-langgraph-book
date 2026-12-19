"""Figure of 52.3: expected tool calls found, called with wrong
arguments, and missing, per tool (seed 0). Reads calls.json, which
s3_calls.py writes; saves images/charts/ch52-calls.png."""
import json

from larch import plots

tally = json.load(open("calls.json", encoding="utf-8"))
kinds = [("found", "found"), ("wrong", "right tool, wrong arguments"),
         ("missing", "never called")]
tools = sorted({t for k, _ in kinds for t in tally[k]},
               key=lambda t: (sum(tally[k].get(t, 0) for k, _ in kinds),
                              t), reverse=False)
fig, ax = plots.fig(height=2.4)
left = [0] * len(tools)
for i, (key, label) in enumerate(kinds):
    n = [tally[key].get(t, 0) for t in tools]
    ax.barh(tools, n, left=left, height=0.62, label=label,
            color=plots.FILLS[(0, 1, 2)[i]], hatch=("", "////", "")[i],
            edgecolor="#000000", linewidth=0.5)
    left = [a + b for a, b in zip(left, n)]
for y, (t, total) in enumerate(zip(tools, left)):
    ax.text(total + 0.6, y, f"{tally['found'].get(t, 0)} of {total}",
            va="center", fontsize=7.5)
ax.set_xlim(0, 46)
ax.set_xlabel("expected calls over the 60 gold tasks (seed 0)")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.legend(loc="lower right", frameon=False)
print(plots.save(fig, "ch52-calls"))
