"""What create_deep_agent builds, read from the call it makes."""
import inspect
from textwrap import fill

import deepagents.graph
from deepagents import create_deep_agent
from langchain.agents import create_agent

import larch
from larch.models import scripted

sig = inspect.signature(create_deep_agent).parameters.values()
print(fill(" ".join(f"{p.name}={p.default!r}" for p in sig), 66))

passed = {}                              # what it hands on
real = deepagents.graph.create_agent
def spy(model, **kwargs):                # create_deep_agent ends
    passed.update(kwargs)                # with this call
    return real(model, **kwargs)
deepagents.graph.create_agent = spy

larch.reset()
model = scripted("Noted.", "Noted.")
agent = create_deep_agent(model)
names = [type(m).__name__.removesuffix("Middleware")
         for m in passed["middleware"]]
print(fill("stack: " + ", ".join(names), 66,
           subsequent_indent="       "))
print("system prompt:", passed["system_prompt"], "| limit:",
      agent.config["recursion_limit"], "| channels:",
      type(agent.channels["messages"]).__name__)
for build in (create_agent(model), agent):
    build.invoke({"messages": [("user", "Hi")]})
    turn = model.last_turn
    print(f"{turn.input_tokens:5,} in:", *turn.tool_names)
