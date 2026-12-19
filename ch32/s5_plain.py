"""The problem of 32.5: a client in an ordinary key works until a
checkpointer has to save it."""
from typing import Any

from typing_extensions import TypedDict

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from larch import shop


class Plain(TypedDict, total=False):
    client: Any                                 # an ordinary key
    status: str

def connect(state: Plain) -> dict:
    return {"client": shop.open()}

def look(state: Plain) -> dict:
    t = state["client"].track_shipment("LL-12006")
    return {"status": t["status"]}

larch.reset()
builder = StateGraph(Plain).add_sequence([connect, look])
builder.add_edge(START, "connect")
print("no saver:", builder.compile().invoke({})["status"])
graph = builder.compile(checkpointer=InMemorySaver())
try:
    graph.invoke({}, {"configurable": {"thread_id": "1"}})
except TypeError as e:
    print("saver:   ", type(e).__name__, e)
