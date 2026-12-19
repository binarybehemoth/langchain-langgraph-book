"""Figure of 54.1: the input of each model call of S1, by part."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import larch
from langchain_core.messages import SystemMessage
from larch import plots, tokens
from larch.models import get_model
from larch.shop.tools import SUPPORT

from ch21.support_agent import PROMPT, build_agent

QUESTION = ("Where is my order LL-12006?"
            " sofia.brandt@mailhaven.example")
larch.reset()
messages = build_agent(get_model()).invoke(
    {"messages": [("user", QUESTION)]})["messages"]

PARTS = ("tool schemas", "system prompt", "question and calls",
         "tool results")
KIND = {"human": "question and calls", "ai": "question and calls",
        "tool": "tool results"}
rows = []
for i, m in enumerate(messages):
    if m.type != "ai":
        continue
    row = dict.fromkeys(PARTS, 0)
    row["tool schemas"] = tokens.count_tools(SUPPORT)
    row["system prompt"] = tokens.count_message(SystemMessage(PROMPT))
    for earlier in messages[:i]:
        row[KIND[earlier.type]] += tokens.count_message(earlier)
    assert sum(row.values()) == m.usage_metadata["input_tokens"]
    rows.append(row)
    print(f"call {len(rows)}", row, sum(row.values()))

fig, ax = plots.fig(height=1.7)
xs = range(1, len(rows) + 1)
bottom = [0] * len(rows)
for k, part in enumerate(PARTS):
    ys = [r[part] for r in rows]
    bars = ax.bar(xs, ys, 0.6, bottom=bottom, label=part,
                  color=plots.FILLS[k], edgecolor="#000000",
                  linewidth=0.6, zorder=2)
    for patch in bars:
        patch.set_hatch(plots.HATCHES[k] or None)
    bottom = [b + y for b, y in zip(bottom, ys)]
for x, top in zip(xs, bottom):
    ax.text(x, top + 60, f"{top:,}", ha="center", va="bottom",
            fontsize=7.5)
ax.set_xticks(list(xs), [f"call {x}" for x in xs])
ax.set_ylabel("input tokens")
ax.set_ylim(0, 4700)
ax.set_xlim(0.5, len(rows) + 2.6)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="center right",
          frameon=False, fontsize=7.5)
print(plots.save(fig, "ch54-where"))
