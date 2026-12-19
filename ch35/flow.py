"""The refund request of 30.4 in three nodes, for Chapter 35."""
import operator
from typing import Annotated

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from larch import shop


class Refund(TypedDict, total=False):
    order_id: str
    amount: float
    decision: str
    approved_by: str                    # a staff id, above USD 100
    log: Annotated[list[str], operator.add]   # appends (32.3)

def lookup(state) -> dict:
    item = shop.get_order(state["order_id"])["items"][0]
    return {"amount": item["unit_price"], "log": ["lookup"]}

def decide(state) -> dict:
    ok = state["amount"] <= 100         # the assistant's limit
    return {"decision": "refund" if ok else "ask",
            "log": ["decide"]}

def act(state) -> dict:                 # money moves here
    shop.refund_order(state["order_id"], state["amount"], "igniter",
                      approved_by=state.get("approved_by"))
    return {"log": ["act"]}

def route(state) -> str:
    return "act" if state["decision"] == "refund" else END

def build(checkpointer=None):
    g = StateGraph(Refund)
    g.add_sequence([lookup, decide]).add_edge(START, "lookup")
    g.add_node(act)
    g.add_conditional_edges("decide", route, ["act", END])
    return g.compile(checkpointer=checkpointer)
