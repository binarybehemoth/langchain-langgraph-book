"""What create_agent did, one graph step at a time."""
import larch
from langchain.agents import create_agent
from larch.models import get_model
from larch.shop.tools import make_tools

from ch05.s1_task import QUESTION, SYSTEM, TOOL_NAMES

larch.reset()
agent = create_agent(get_model(), make_tools(names=TOOL_NAMES),
                     system_prompt=SYSTEM)

print(type(agent).__name__, list(agent.get_graph().nodes))
question = {"messages": [("user", QUESTION)]}
for part in agent.stream(question, stream_mode="updates",
                         version="v2"):
    for node, update in part["data"].items():
        kinds = [type(m).__name__ for m in update["messages"]]
        print(part["type"], "|", node, "->", kinds)
