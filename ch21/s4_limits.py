"""A model that never stops, under two kinds of limit."""
import larch
from langchain.agents.middleware import ModelCallLimitMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from larch.models import call, scripted

from ch21.support_agent import build_agent

ASK = {"messages": [("user", "Has LL-12006 moved yet?")]}
AGAIN = call("track_shipment", order_id="LL-12006")  # forever

larch.reset()
agent = build_agent(scripted(AGAIN, loop=True),
                    checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "s4"},
          "recursion_limit": 7}
try:
    agent.invoke(ASK, config)
except GraphRecursionError as e:
    print(f"{type(e).__name__}:\n  {str(e).split('.')[0]}")
saved = agent.get_state(config)     # what the run had done
print("saved:", [m.type for m in saved.values["messages"]])

limit = ModelCallLimitMiddleware(run_limit=4)
agent = build_agent(scripted(AGAIN, loop=True),
                    middleware=[limit])
out = agent.invoke(ASK)
print("ended after", len(out["messages"]), "messages; the last:")
print("  ", repr(out["messages"][-1].text))
