"""A shop client in runtime context: never saved, passed again on
every resume."""
from dataclasses import dataclass

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

import larch
from larch import shop
from larch.shop import Shop

from ch36.refund_flow import S3, RefundState


@dataclass(frozen=True)
class Desk:                      # fixed for one run, never saved
    shop: Shop                   # a connection: not serializable
    refund_limit: float = 100.0

def refund(state: RefundState, runtime: Runtime[Desk]) -> dict:
    desk = runtime.context
    order = desk.shop.get_order(state["order_id"])
    amount = next(i["line_total"] for i in order["items"]
                  if i["sku"] == state["sku"])
    reviewer = None
    if amount > desk.refund_limit:
        reviewer = interrupt({"amount": amount})    # 37.2
    paid = desk.shop.refund_order(
        state["order_id"], amount, state["reason"],
        approved_by=reviewer)
    return {"refund_id": paid["refund_id"]}

graph = (StateGraph(RefundState, context_schema=Desk)
         .add_node(refund).add_edge(START, "refund")
         .compile(checkpointer=InMemorySaver()))
larch.reset()
s, cfg = shop.open(), {"configurable": {"thread_id": "LL-10877"}}
graph.invoke(S3, cfg, context=Desk(s))      # pauses at interrupt
try:                                    # the next morning
    graph.invoke(Command(resume="ST-03"), cfg)
except AttributeError as e:
    print("resumed without context:", e)
out = graph.invoke(Command(resume="ST-03"), cfg,
                   context={"shop": s})      # a dict works too
print("resumed with context:", out["refund_id"], "approved by",
      s.ledger("LL-10877")[0]["approved_by"])
history = list(graph.get_state_history(cfg))
print(f"{len(history)} checkpoints:",
      sorted({key for snap in history for key in snap.values}))
