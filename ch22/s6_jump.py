"""Ending a run from a hook, with and without can_jump_to (S3)."""
import larch
from langchain.agents import AgentState
from langchain.agents.middleware import before_model
from langchain.messages import AIMessage
from langgraph.runtime import Runtime
from larch.models import call, scripted

from ch21.support_agent import build_agent

REPLY = "A supervisor must approve this refund; I passed it on."


def handover(state: AgentState, runtime: Runtime) -> dict | None:
    last = state["messages"][-1]
    if last.type == "tool" and "needs_approval" in last.text:
        return {"jump_to": "end", "messages": [AIMessage(REPLY)]}
    return None


ASK = {"messages": [("user", "Refund my tent, LL-10877.")]}
for hook in (before_model(can_jump_to=["end"])(handover),
             before_model(handover)):        # no can_jump_to
    larch.reset()
    model = scripted(call("refund_order", order_id="LL-10877",
                          amount=349.0, reason="cracked pole"),
                     "Sorry, I cannot refund this tent myself.")
    out = build_agent(model, middleware=[hook]).invoke(ASK)
    print("model calls:", model.calls)
    for message in out["messages"][3:]:
        print(" ", message.type, message.text)
