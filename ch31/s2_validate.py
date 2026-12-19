"""When a Pydantic state is validated: on a node's input."""
from pydantic import BaseModel, ValidationError

from langgraph.graph import START, StateGraph


class Refund(BaseModel):
    order_id: str
    amount: float = 0.0

def fill(state: Refund) -> dict:
    return {"amount": "fifty-four"}    # a bug: text, not a number

def issue(state: Refund) -> dict:
    return {}


for nodes, version in [([fill, issue], "v1"), ([fill], "v1"),
                       ([fill], "v2")]:
    graph = (StateGraph(Refund).add_sequence(nodes)
             .add_edge(START, "fill").compile())
    print(f"{len(nodes)} node(s), {version}:", end=" ")
    try:
        out = graph.invoke({"order_id": "LL-10423"},
                           version=version)
        print("returns", out["amount"])
    except ValidationError as e:
        note = getattr(e, "__notes__", ["no note"])[0]
        print("ValidationError,", note.split(" and path")[0])
