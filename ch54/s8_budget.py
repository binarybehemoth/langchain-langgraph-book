"""A budget for every answer, and what it does to a runaway."""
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
from larch.models import call, get_model, scripted

from ch21.support_agent import build_agent
from ch52.shop_agent import scorecard
from ch54.guard import CostGuard


def agent(shop, seed, guard=()):
    return build_agent(get_model(seed=seed), shop=shop,
                       middleware=guard)


plain = scorecard(agent, name="no limit", repetitions=2)
dearest = max(r.usd for r in plain.rows)
print(f"no limit   solved {plain.estimate('solved')},"
      f" dearest USD {dearest:.4f}")
for limit in (0.02, 0.005):
    e = scorecard(lambda shop, seed: agent(
        shop, seed, [CostGuard(limit)]), repetitions=2)
    solved = e.estimate("solved").mean
    paired = e.compare(plain, "solved").diff
    print(f"USD {limit:<6} solved {solved:.3f}, paired {paired}")

larch.reset()
again = call("get_order", order_id="LL-12006")
loop = scripted(lambda turn: again, loop=True)    # never stops
out = build_agent(loop, middleware=[CostGuard(0.02)]).invoke(
    {"messages": [("user", "Where is LL-12006?")]},
    {"recursion_limit": 10_000})
print(f"runaway: {loop.calls} model calls, then:\n"
      f"{out['messages'][-1].text}")
