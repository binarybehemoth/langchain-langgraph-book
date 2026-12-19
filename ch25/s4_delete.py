"""Deleting old turns from the thread itself, then the thread."""
import larch
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch25.s4_trim import last_turns
from ch25.turns import LOOKUP, TURNS, conversation


@before_model
def forget(state, runtime) -> dict | None:   # changes the thread
    kept = last_turns(state["messages"])
    if len(kept) < len(state["messages"]):
        return {"messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES), *kept]}
    return None


larch.reset()
saver = InMemorySaver()
agent = build_agent(tools=make_tools(names=LOOKUP),
                    middleware=[forget], checkpointer=saver)
conversation(agent)
maya = {"configurable": {"thread_id": "maya-1"}}
history = list(agent.get_state_history(maya))
old = [s for s in history
       if TURNS[0] in [m.text for m in s.values["messages"]]]
print("first question in", len(old), "of", len(history))
saver.delete_thread("maya-1")
print("after delete_thread:", agent.get_state(maya).values)
