"""What needs no decision is done before the model is asked."""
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

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from larch.models import get_model

from ch21.support_agent import build_agent
from ch52.shop_agent import scorecard


class LookUpOrder(AgentMiddleware):
    """Fetch the order the customer names, before the model."""

    def __init__(self, shop):
        super().__init__()
        self.shop = shop

    def before_agent(self, state, runtime):
        found = re.search(r"LL-\d{5}", state["messages"][-1].text)
        if not found:
            return None
        try:
            order = self.shop.get_order(found[0])
        except Exception:       # unknown: the model deals with it
            return None
        ask = {"name": "get_order", "id": "prefetch",
               "args": {"order_id": found[0]}}
        result = json.dumps(order, default=str)
        return {"messages": [
            AIMessage("", tool_calls=[ask]),
            ToolMessage(result, name="get_order",
                        tool_call_id="prefetch")]}


def agent(shop, seed, middleware=()):
    return build_agent(get_model(seed=seed), shop=shop,
                       middleware=middleware)


before = scorecard(agent, name="as it is", repetitions=2)
after = scorecard(lambda shop, seed: agent(
    shop, seed, [LookUpOrder(shop)]), name="order first",
    repetitions=2)
for e in (before, after):
    print(f"{e.name:11} solved {e.estimate('solved').mean:.0%},"
          f" {e.estimate('tokens').mean:,.0f} tokens,"
          f" p95 {e.quantile('seconds', 0.95):.1f} s")
print("paired solved:", after.compare(before, "solved").diff)
