"""The same shop assistant with create_agent."""
import larch
from langchain.agents import create_agent
from larch.models import get_model
from larch.shop.tools import make_tools

from ch05.s1_task import QUESTION, SYSTEM, TOOL_NAMES, passes

larch.reset()
model = get_model()                     # the simulated assistant
agent = create_agent(model, make_tools(names=TOOL_NAMES),
                     system_prompt=SYSTEM)
result = agent.invoke({"messages": [("user", QUESTION)]})

messages = result["messages"]
print([m.type for m in messages])
print("passes the check:", passes(messages[-1].text))
print("model calls:", model.calls, "| tokens:", sum(
    m.usage_metadata["total_tokens"] for m in messages
    if m.type == "ai"))
