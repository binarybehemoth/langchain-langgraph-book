"""The refund request as a StateGraph with a checkpointer."""
from typing import TypedDict

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from larch import shop


class Request(TypedDict, total=False):  # the state: plain data
    order_id: str
    amount: float
    status: str

def look_up(state: Request) -> dict:    # a node: a step of work
    order = shop.get_order(state["order_id"])
    late = order["days_since_delivery"] > 30
    return {"status": "refused" if late else "looked up"}

def refund(state: Request) -> dict:     # a node that acts
    shop.refund_order(state["order_id"], state["amount"], "fault")
    return {"status": "refunded"}

def route(state: Request) -> str:       # the conditional edge
    ok = state["status"] == "looked up" and state["amount"] <= 100
    return "refund" if ok else END      # over USD 100: Chapter 37

builder = StateGraph(Request)
builder.add_node(look_up)
builder.add_node(refund)
builder.add_edge(START, "look_up")
builder.add_conditional_edges("look_up", route, ["refund", END])
builder.add_edge("refund", END)
graph = builder.compile(checkpointer=InMemorySaver())

larch.reset()
for order, amount in [("LL-10423", 54.0), ("LL-11502", 189.0)]:
    cfg = {"configurable": {"thread_id": order}}
    out = graph.invoke({"order_id": order, "amount": amount}, cfg)
    saved = list(graph.get_state_history(cfg))
    print(order, out["status"], "| checkpoints:", len(saved),
          "| ledger rows:", len(shop.default().ledger(order)))
