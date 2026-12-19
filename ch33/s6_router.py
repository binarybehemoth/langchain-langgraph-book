"""Routing: a model picks the desk; each desk is its own node."""
from typing import Literal, get_args

from pydantic import BaseModel
from typing_extensions import TypedDict

import larch
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from larch.models import get_model

Desk = Literal["billing", "shipping", "returns"]

class Route(BaseModel):
    """The desk that should handle a support message."""
    route: Desk

class Case(TypedDict, total=False):
    text: str
    desk: str
    reply: str

def make_desk(name: str):                 # stands in for a team
    def desk(state: Case) -> dict:
        return {"reply": f"{name} desk"}
    return desk

router = get_model().with_structured_output(Route)   # one call

def triage(state: Case) -> Command[Desk]:
    desk = router.invoke(state["text"]).route
    return Command(update={"desk": desk}, goto=desk)

builder = StateGraph(Case).add_node(triage)
for name in get_args(Desk):
    builder.add_node(name, make_desk(name))
graph = builder.add_edge(START, "triage").compile()

if __name__ == "__main__":
    larch.reset()
    for text in ("I was charged twice for order LL-10423.",
                 "My parcel LL-12006 has not moved for a week.",
                 "Can I return the boots from LL-11764? "
                 "Too small."):
        reply = graph.invoke({"text": text})["reply"]
        print(f"{text:48} -> {reply}")
