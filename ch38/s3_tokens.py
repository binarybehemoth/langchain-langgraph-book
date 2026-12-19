"""Tokens from any node: a helper, a hidden call, a whole reply."""
import larch
from langchain.messages import AIMessage
from langgraph.constants import TAG_NOSTREAM
from langgraph.graph import START, MessagesState, StateGraph
from larch.models import scripted

from ch38.s1_agent import ASK

larch.reset()
writer = scripted("Parcel is late.")
judge = scripted("polite").with_config(tags=[TAG_NOSTREAM])
whole = scripted("Sorry for the wait.", disable_streaming=True)

def summarize(text: str) -> AIMessage:   # a helper, not a node
    return writer.invoke(f"Summarize: {text}")

def draft(state):
    return {"messages": [summarize(state["messages"][-1].text)]}

def check(state):
    return {"messages": [judge.invoke("Is the draft polite?"),
                         whole.invoke("Apologize."),
                         AIMessage("Ticket TK-7 is open.")]}

graph = (StateGraph(MessagesState).add_sequence([draft, check])
         .add_edge(START, "draft").compile())
for part in graph.stream(ASK, stream_mode="messages",
                         version="v2"):
    msg, meta = part["data"]
    print(f"{meta['langgraph_node']:9}",
          f"{type(msg).__name__:14} {msg.text!r}")
