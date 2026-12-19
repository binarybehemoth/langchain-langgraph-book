"""Ask for missing input: one interrupt() per round, in a loop."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from larch import shop
from larch.shop.services import ServiceError
from typing_extensions import TypedDict


class Need(TypedDict, total=False):
    email: str
    order_id: str


def one_node(fn):                   # START -> fn, with a saver
    builder = StateGraph(Need)
    builder.add_node(fn.__name__, fn)
    builder.add_edge(START, fn.__name__)
    return builder.compile(checkpointer=InMemorySaver())


def need_order(state: Need) -> dict:
    question = "Which order is the tent from?"
    while True:                     # every answer is checked
        text = interrupt(question).strip().upper()
        try:
            order = shop.default().get_order(text)
        except ServiceError:        # bad_request or not_found
            order = {}
        if order.get("email") == state["email"]:     # hb-043
            return {"order_id": text}
        question = f"{text!r} is not one of your orders."

larch.reset()
graph = one_node(need_order)
config = {"configurable": {"thread_id": "jonah"}}
out = graph.invoke({"email": "jonah.whitley@quartzpost.example"},
                   config, version="v2")
for answer in ("my tent", "LL-10423", "ll-10877"):
    print(f"{out.interrupts[0].value:38} <- {answer}")
    out = graph.invoke(Command(resume=answer), config,
                       version="v2")
calls = [a for a in shop.default().audit()
         if a["service"] == "get_order"]
print(out.value["order_id"], "| get_order calls:", len(calls))
