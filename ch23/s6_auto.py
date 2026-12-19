"""A decision model blocks risky tool calls (23.6.2)."""
import textwrap

import larch
from langchain.agents.middleware import AutoModeMiddleware
from larch import shop
from larch.models import call, scripted

from ch21.support_agent import build_agent
from s5_rules import Rules

larch.reset()
rules = Rules()
model = scripted(call("get_order", order_id="LL-10423"),
                 call("refund_order", order_id="LL-10423",
                      amount=54.0, reason="defective igniter"),
                 "I could not refund it.")
auto = AutoModeMiddleware(tools=["refund_order"],
                          classifier=rules)
out = build_agent(model, middleware=[auto]).invoke(
    {"messages": [("user", "Refund the stove of LL-10423.")]})
blocked = out["messages"][-2]
print(textwrap.fill(f"{blocked.status}: {blocked.text}", 66,
                    subsequent_indent="  "))
print("classifier calls:", rules.calls, "| refunds:",
      len(shop.default().ledger(order_id="LL-10423")))
