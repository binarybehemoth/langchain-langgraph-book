"""Parallelization: three independent questions, one message."""
import operator
from typing import Annotated, Literal

from pydantic import BaseModel
from typing_extensions import TypedDict

import larch
from langgraph.graph import START, StateGraph
from larch.models import get_model


class Order(BaseModel):
    """The order the message is about, if any."""
    order_id: str | None

class Urgency(BaseModel):
    """How fast the message needs an answer."""
    urgency: Literal["low", "normal", "high", "urgent"]

class Mood(BaseModel):
    """How the customer feels."""
    sentiment: Literal["negative", "neutral", "positive"]


class Intake(TypedDict, total=False):
    text: str
    facts: Annotated[dict, operator.or_]   # each branch adds keys
    ticket: str

model = get_model()                      # LARCH_MODEL: a real one

def ask(schema: type[BaseModel]):
    def node(state: Intake) -> dict:
        reply = model.with_structured_output(schema).invoke(
            state["text"])
        return {"facts": reply.model_dump()}
    node.__name__ = schema.__name__.lower()
    return node

def merge(state: Intake) -> dict:
    f = state["facts"]
    return {"ticket": f"{f['order_id']}, {f['urgency']}, "
                      f"{f['sentiment']}"}

builder = StateGraph(Intake).add_node(merge)
for schema in (Order, Urgency, Mood):
    node = ask(schema)
    builder.add_node(node).add_edge(START, node.__name__)
builder.add_edge(["order", "urgency", "mood"], "merge")
graph = builder.compile()

if __name__ == "__main__":
    larch.reset()
    for text in (
            "Parcel LL-12006 is stuck since November 23. Awful.",
            "Thanks! The boots fit well. Do you sell laces?"):
        print(graph.invoke({"text": text})["ticket"])
    print("model calls:", model.calls)
