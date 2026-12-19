"""A person approves the refund before it runs (23.6.1)."""
import larch
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from ch21.support_agent import build_agent

S2 = {"messages": [("user", "The stove in my order LL-10423 "
                    "arrived broken. Refund please. "
                    "maya.ortiz@fernmail.example")]}
APPROVE = Command(resume={"decisions": [{"type": "approve"}]})

larch.reset()
gate = HumanInTheLoopMiddleware(
    interrupt_on={"refund_order": True})        # pause before it
agent = build_agent(middleware=[gate],
                    checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "maya"}}
out = agent.invoke(S2, config, version="v2")
asked = out.interrupts[0].value["action_requests"][0]
print("paused before:", asked["name"], asked["args"]["amount"])
out = agent.invoke(APPROVE, config, version="v2")
print("approved:", out.value["messages"][-1].text[:44], "...")
