from typing import Annotated, Any

from typing_extensions import TypedDict

import larch
from langgraph.channels import EphemeralValue, UntrackedValue
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from larch import shop


class Lookup(TypedDict, total=False):
    client: Annotated[Any, UntrackedValue]      # never saved
    hint: Annotated[str, EphemeralValue]        # one step
    status: str

def connect(state: Lookup) -> dict:
    return {"client": shop.open(), "hint": "trace it"}

def look(state: Lookup) -> dict:
    t = state["client"].track_shipment("LL-12006")
    return {"status": f"{t['status']}, hint: {state['hint']}"}

larch.reset()
graph = (StateGraph(Lookup).add_sequence([connect, look])
         .add_edge(START, "connect")
         .compile(checkpointer=InMemorySaver()))
kinds = [type(c).__name__ for c in graph.channels.values()]
print("channels:", kinds[:3])                  # the three keys
cfg = {"configurable": {"thread_id": "LL-12006"}}
out = graph.invoke({}, cfg)
print("returned:", sorted(out), "|", out["status"])
saved = {s.metadata["step"]: sorted(s.values)
         for s in graph.get_state_history(cfg)}
print("saved:", saved)
