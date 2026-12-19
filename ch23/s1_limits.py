"""Call limits on the shop's agent: per thread and per tool."""
import larch
from langchain.agents.middleware import (
    ModelCallLimitMiddleware, ToolCallLimitMiddleware)
from langgraph.checkpoint.memory import InMemorySaver
from larch.models import call, scripted

from ch21.support_agent import build_agent

larch.reset()
TRACK = call("track_shipment", order_id="LL-12006")
agent = build_agent(scripted(TRACK, "It is late.", loop=True),
                    checkpointer=InMemorySaver(), middleware=[
    ModelCallLimitMiddleware(thread_limit=3, run_limit=2)])
config = {"configurable": {"thread_id": "sofia"}}
for turn in ("Where is LL-12006?", "Any news on it?"):
    out = agent.invoke({"messages": [("user", turn)]}, config)
    print(turn, "->", out["messages"][-1].text)

REFUND = call("refund_order", order_id="LL-10423", amount=54.0,
              reason="defective igniter")
agent = build_agent(scripted(REFUND, REFUND, "Refunded."),
                    middleware=[ToolCallLimitMiddleware(
                        tool_name="refund_order", run_limit=1)])
out = agent.invoke({"messages": [("user", "Refund it.")]})
blocked = out["messages"][-2]            # the second tool result
print(f"{blocked.status}: {blocked.text}")
