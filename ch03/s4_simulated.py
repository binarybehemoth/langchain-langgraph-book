"""The simulated assistant: steady by default, errs with a seed."""
import textwrap

import larch
from langchain.agents import create_agent
from larch.models import get_model
from larch.shop.tools import make_tools
from larch.sim import explain

tools = make_tools(names=("get_order", "track_shipment"))
question = {"messages": [("user", "Where is my order LL-12006?")]}
for label, model in (("get_model()", get_model()),
                     ("get_model(seed=0)", get_model(seed=0))):
    larch.reset()
    out = create_agent(model, tools).invoke(question)
    calls = [c["name"] for m in out["messages"] if m.type == "ai"
             for c in m.tool_calls]
    print(f"--- {label}: tool calls {calls}")
    print(textwrap.fill(out["messages"][-1].text, 66))
    print(explain(model).splitlines()[-2])
