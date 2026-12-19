"""Edit state through the answer: a reviewer corrects a claim."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Claim(TypedDict, total=False):
    order_id: str
    amount: float
    reason: str
    approved_by: str


def one_node(fn):                   # START -> fn, with a saver
    builder = StateGraph(Claim)
    builder.add_node(fn.__name__, fn)
    builder.add_edge(START, fn.__name__)
    return builder.compile(checkpointer=InMemorySaver())


class Fix(BaseModel):               # what a reviewer may set
    reviewer: str
    amount: float = Field(gt=0)
    reason: str = Field(min_length=5)

def review(state: Claim) -> dict:
    fix = interrupt({"amount": state["amount"],
                     "reason": state["reason"]},
                    response_schema=Fix)
    return {"amount": fix.amount, "reason": fix.reason,
            "approved_by": fix.reviewer}

graph = one_node(review)
config = {"configurable": {"thread_id": "LL-10877"}}
graph.invoke({"amount": 349.0, "reason": "pole snapped"}, config)
out = graph.invoke(Command(resume={
    "reviewer": "ST-03", "amount": 300.0,
    "reason": "pole hub cracked; he keeps the fly"}), config)
print(out["amount"], out["approved_by"], "|", out["reason"])
