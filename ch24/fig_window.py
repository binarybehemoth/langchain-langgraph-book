"""Figure for 24.2: what each call of S2 sends, part by part."""
import larch
from langchain.messages import SystemMessage
from larch import plots, tokens
from larch.models import get_model
from larch.shop.tools import SUPPORT_NAMES, make_tools, many

from ch21.support_agent import PROMPT, build_agent

larch.reset()
out = build_agent(get_model()).invoke({"messages": [(
    "user", "The stove in my order LL-10423 arrived broken. "
            "Refund please. maya.ortiz@fernmail.example")]})
system = tokens.count_message(SystemMessage(PROMPT))
schemas = tokens.count_tools(make_tools(names=SUPPORT_NAMES))
rows = []
seen: list = []
for m in out["messages"]:
    if m.type == "ai":              # its call saw `seen`
        talk = sum(tokens.count_message(x) for x in seen
                   if x.type in ("human", "ai"))
        results = sum(tokens.count_message(x) for x in seen
                      if x.type == "tool")
        rows.append([system, schemas, talk, results])
    seen.append(m)
labels = [f"call {i}" for i in range(1, len(rows) + 1)]
rows.append([system, tokens.count_tools(many(40)), *rows[-1][2:]])
labels.append("call 3,\n40 tools")
parts = ["system prompt", "tool schemas", "customer and model",
         "tool results"]
fig, ax = plots.fig(height=2.1)
ys = list(range(len(rows)))[::-1]
left = [0] * len(rows)
for j, part in enumerate(parts):
    widths = [r[j] for r in rows]
    ax.barh(ys, widths, 0.62, left=left, color=plots.FILLS[j],
            hatch=plots.HATCHES[j] or None, edgecolor="#000000",
            linewidth=0.6, label=part, zorder=2)
    left = [a + b for a, b in zip(left, widths)]
for y, total in zip(ys, left):
    ax.annotate(f"{total:,}", (total, y), xytext=(3, 0),
                textcoords="offset points", va="center",
                fontsize=plots.MIN_PT)
ax.set_yticks(ys, labels)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_xlim(0, 8200)
ax.set_xlabel("input tokens of the call (larch.tokens)")
ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0),
          fontsize=plots.MIN_PT)
ax.xaxis.set_major_formatter("{x:,.0f}")
print([r + [sum(r)] for r in rows])
print(plots.save(fig, "ch24-window").name)
