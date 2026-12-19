"""Task t28: the failed run beside a good one, step by step."""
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

import larch
from larch import shop
from larch.models import get_model

from ch21.support_agent import build_agent
from ch50.tracer import Tracer
from ch52.shop_agent import TASKS

QUESTION = TASKS["t28"].messages[0]


def run(seed: int):
    """t28 once on a fresh shop, traced."""
    larch.reset()
    s = shop.open()
    shop.use(s)
    tracer = Tracer()
    agent = build_agent(get_model(seed=seed), shop=s)
    out = agent.invoke({"messages": [("user", QUESTION)]},
                       {"callbacks": [tracer]})
    return tracer, out["messages"]


def decision(m) -> str:             # what one AI message decided
    calls = [f"{c['name']}{tuple(c['args'].values())}"
             for c in m.tool_calls]
    return ", ".join(calls) or "answer: " + m.text


(bad, a), (good, b) = run(0), run(1)
bad.show()                          # the tree of the failed run
steps = [i for i, m in enumerate(a) if m.type == "ai"]
for n, i in enumerate(steps, 1):
    x, y = decision(a[i]), decision(b[i])
    seen = [m.text for m in a[:i]] == [m.text for m in b[:i]]
    print(f"step {n}: {'same' if x == y else 'DIFFERENT'}, "
          f"after the same messages: {seen}")
    print(f"   bad : {x[:57]}\n   good: {y[:57]}")
    if x != y:
        order = json.loads(a[i - 1].text)   # the last tool result
        print("   it had read: refundable", order["refundable"],
              "| line_total", order["items"][0]["line_total"])
        break
