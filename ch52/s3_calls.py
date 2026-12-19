"""Expected against made tool calls over the 60 gold tasks."""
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

import json
from collections import Counter
from dataclasses import replace

from larch.models import get_model

from ch21.support_agent import build_agent
from ch52.shop_agent import TASKS, calls_of, scorecard

ACTS = {"refund_order", "create_return", "create_ticket",
        "send_email"}                       # calls with effects
card = scorecard(lambda shop, seed: build_agent(
    get_model(seed=seed), shop=shop))       # seed 0
tally = {k: Counter() for k in ("found", "wrong", "missing",
                                "extra")}
effect = 0                                  # extras that ran
for r in card.rows:
    task, made = TASKS[r.example], calls_of(r.outputs)
    for want in task.calls:                 # recall
        if replace(task, calls=(want,)).calls_ok(made):
            tally["found"][want.name] += 1
        elif want.name in {name for name, _ in made}:
            tally["wrong"][want.name] += 1  # right tool
        else:
            tally["missing"][want.name] += 1
    left = Counter(c.name for c in task.calls)
    ran = {m.tool_call_id for m in r.outputs["messages"]
           if m.type == "tool" and m.status == "success"}
    for m in r.outputs["messages"]:         # beyond the plan
        for c in getattr(m, "tool_calls", []):
            if left[c["name"]]:
                left[c["name"]] -= 1
            else:
                tally["extra"][c["name"]] += 1
                effect += c["name"] in ACTS and c["id"] in ran
for kind, n in tally.items():
    top = ", ".join(f"{k} {v}" for k, v in n.most_common(2))
    print(f"{kind:8}{n.total():3}: {top}")
acts = sum(tally["extra"][a] for a in ACTS)
print(f"extra with an effect: {acts}, took effect: {effect}")
with open("calls.json", "w", encoding="utf-8") as f:   # figure
    json.dump({k: dict(v) for k, v in tally.items()}, f, indent=1)
