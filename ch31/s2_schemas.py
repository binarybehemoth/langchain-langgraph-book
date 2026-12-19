"""One node, three state schemas, an amount as text or missing."""
from dataclasses import dataclass

from pydantic import BaseModel
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph


class AsDict(TypedDict):
    order_id: str
    amount: float

@dataclass
class AsDataclass:
    order_id: str
    amount: float

class AsModel(BaseModel):
    order_id: str
    amount: float

def look(state) -> dict:                     # changes nothing
    amount = (state["amount"] if isinstance(state, dict)
              else state.amount)
    print(f"node: {type(state).__name__}, {amount!r}", end="  ")
    return {}


for extra in ({"amount": "54.00"}, {}):      # {}: no amount
    for schema in (AsDict, AsDataclass, AsModel):
        graph = (StateGraph(schema).add_node(look)
                 .add_edge(START, "look").compile())
        print(f"{schema.__name__:11} {extra.get('amount')!r:7}",
              end=" ")
        try:
            out = graph.invoke({"order_id": "LL-10423", **extra})
            print("out:", type(out).__name__, repr(out["amount"]))
        except Exception as e:
            print(type(e).__name__)
