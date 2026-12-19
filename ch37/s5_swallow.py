"""A try/except round interrupt() swallows the pause."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt
from larch import shop
from larch.shop.services import ServiceError
from typing_extensions import TypedDict

CONFIG = {"configurable": {"thread_id": "LL-10877"}}


class Check(TypedDict, total=False):
    order_id: str
    decision: str


def one_node(fn):                   # START -> fn, with a saver
    builder = StateGraph(Check)
    builder.add_node("approve", fn)
    builder.add_edge(START, "approve")
    return builder.compile(checkpointer=InMemorySaver())


def approve_with(catch: type[Exception]):
    def approve(state: Check) -> dict:
        try:
            order = shop.default().get_order(state["order_id"])
            answer = interrupt({"order_id": order["order_id"],
                                "paid": order["paid"]})
        except catch as e:          # meant for the shop's errors
            return {"decision": f"error: {type(e).__name__}"}
        return {"decision": answer}
    return approve

larch.reset()
for catch in (Exception, ServiceError):
    graph = one_node(approve_with(catch))
    out = graph.invoke({"order_id": "LL-10877"}, CONFIG)
    print(f"except {catch.__name__}:", out.get("decision"),
          "| waits at:", graph.get_state(CONFIG).next)
