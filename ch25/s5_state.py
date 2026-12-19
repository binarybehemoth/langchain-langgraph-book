"""A state key outlives the messages that brought it."""
from typing import NotRequired

import larch
from langchain.agents import AgentState
from langchain.messages import RemoveMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from larch.models import call, scripted

from ch21.support_agent import build_agent
from ch25.turns import TURNS, ask


class ShopState(AgentState):
    order_id: NotRequired[str]          # saved with the thread


@tool
def order_in_focus(runtime: ToolRuntime) -> str:
    """The order this conversation is about."""
    return runtime.state.get("order_id", "none")


larch.reset()
model = scripted("It was delivered.", call("order_in_focus"),
                 "You asked about LL-10423.")
agent = build_agent(model, tools=[order_in_focus],
                    state_schema=ShopState,
                    checkpointer=InMemorySaver())
maya = {"configurable": {"thread_id": "maya-1"}}
agent.invoke({"messages": [("user", TURNS[0])],
              "order_id": "LL-10423"}, maya)   # set by your app
agent.update_state(maya, {"messages": [   # every message gone
    RemoveMessage(id=REMOVE_ALL_MESSAGES)]})
print("thread:", agent.get_state(maya).values)
out = ask(agent, TURNS[-1], maya)
print("tool read:", out["messages"][-2].text, "| answer:",
      out["messages"][-1].text)
