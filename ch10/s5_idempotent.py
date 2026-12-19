"""A retried refund whose first answer was lost, with and without
an idempotency key."""
import larch
from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from larch import shop
from larch.models import call, scripted
from larch.shop.tools import make_tools

for key in (None, "LL-10423/STV-3310/defect"):
    larch.reset()
    s = shop.open()
    s.fail_next(1, code="timeout", after=True)  # done, reply lost
    model = scripted(call("refund_order", order_id="LL-10423",
                          amount=54.0, reason="defective igniter",
                          idempotency_key=key), "Refunded.")
    retry = ToolRetryMiddleware(initial_delay=0.01, jitter=False)
    tools = make_tools(s, handle_errors=False)
    agent = create_agent(model, tools, middleware=[retry])
    agent.invoke({"messages": [("user", "Refund it.")]})
    print(f"key={key}:", [(r["refund_id"], r["amount"])
                          for r in s.ledger(order_id="LL-10423")])
