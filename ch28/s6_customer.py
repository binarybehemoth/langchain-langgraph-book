from textwrap import fill

import larch
from langchain.agents.middleware import (ModelCallLimitMiddleware,
                                         ToolCallLimitMiddleware)
from larch.models import call, scripted

from ch21.support_agent import build_agent
from ch28.guardrails import for_customer

TRACK = call("track_shipment", order_id="LL-12006")
REFUND = call("refund_order", order_id="LL-10423", amount=20.0,
              reason="dented lid")
LIMITS = [(ModelCallLimitMiddleware(run_limit=2), [TRACK]),
          (ToolCallLimitMiddleware(tool_name="refund_order",
                                   run_limit=1,
                                   exit_behavior="end"),
           [REFUND, REFUND])]
for limit, steps in LIMITS:
    for middleware in ([limit], [for_customer, limit]):
        larch.reset()
        agent = build_agent(scripted(*steps, loop=True),
                            middleware=middleware)
        out = agent.invoke({"messages": [("user", "Go ahead.")]})
        print(fill(f"{len(out['messages'])} messages, the last: "
                   + out["messages"][-1].text, 66,
                   subsequent_indent="  "))
