import larch
from langchain.agents import create_agent
from langchain.agents.structured_output import (ProviderStrategy,
                                                ToolStrategy)
from larch.models import call, scripted
from larch.shop.tools import make_tools

from ch09.triage import Triage

larch.reset()
TOOLS = make_tools(names=["get_order"])
ASK = {"messages": [("user", "My Spark 2 stove from LL-10423 is "
                     "broken. maya.ortiz@fernmail.example")]}
LABELS = {"category": "defect", "urgency": "high",
          "order_id": "LL-10423"}
LOOKUP = call("get_order", order_id="LL-10423")
for fmt, answer in ((ProviderStrategy(Triage), LABELS),
                    (ToolStrategy(Triage),
                     call("Triage", **LABELS))):
    model = scripted(LOOKUP, answer)       # look up, then answer
    agent = create_agent(model, TOOLS, response_format=fmt)
    state = agent.invoke(ASK)
    turn = model.last_turn                 # the 2nd model call
    print(type(fmt).__name__, [m.type for m in state["messages"]])
    print("   tools", turn.tool_names, "| tool_choice",
          turn.tool_choice, "| format",
          bool(turn.response_format))
    print("  ", repr(state["structured_response"]))
print(state["messages"][-1].content[:62], "...")
