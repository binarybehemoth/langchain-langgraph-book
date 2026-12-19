"""An error handler: when the refund service stays down, open a
ticket for a person and apologize instead of crashing."""
import operator
from typing import Annotated

from langgraph.errors import NodeError
from langgraph.graph import START, StateGraph
from langgraph.types import Command, RetryPolicy
from larch import shop
from typing_extensions import TypedDict


class Case(TypedDict, total=False):
    order_id: str
    ticket: str
    log: Annotated[list[str], operator.add]


s = shop.open()


def refund(state: Case) -> dict:
    s.refund_order(state["order_id"], 54.0, "dented stove")
    return {"log": ["refund"]}


def apologize(state: Case) -> dict:
    return {"log": ["apologize"]}


def notify(state: Case) -> dict:
    return {"log": ["notify"]}


def to_people(state: Case, error: NodeError) -> Command:
    ticket = s.create_ticket(
        "maya.ortiz@fernmail.example", "Refund failed",
        f"{error.node}: {error.error}", priority="high")
    return Command(goto="apologize", update={
        "ticket": ticket["ticket_id"], "log": ["to_people"]})

two = RetryPolicy(max_attempts=2, initial_interval=0.01,
                  jitter=False)
builder = StateGraph(Case).add_node(
    refund, retry_policy=two, error_handler=to_people)
builder.add_node(notify).add_node(apologize)
builder.add_edge(START, "refund").add_edge("refund", "notify")
graph = builder.compile()
s.fail_next(2)                           # down for both attempts
out = graph.invoke({"order_id": "LL-10423"})
print(out["log"], out["ticket"])
print([call["error"] for call in s.audit()])
print([n for n in graph.get_graph().nodes if "error" in n])
