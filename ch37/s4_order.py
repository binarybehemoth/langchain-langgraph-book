"""Answers are matched by position: a loop over changing data."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict


class Batch(TypedDict, total=False):
    approved: list[str]


def one_node(fn):                   # START -> fn, with a saver
    builder = StateGraph(Batch)
    builder.add_node(fn.__name__, fn)
    builder.add_edge(START, fn.__name__)
    return builder.compile(checkpointer=InMemorySaver())


QUEUE = ["LL-10877 USD 349.00"]     # waiting now, newest first

def review_queue(state: Batch) -> dict:
    approved = []
    for request in list(QUEUE):     # read again at every start
        if interrupt(f"Approve {request}?") == "yes":
            approved.append(request)
    return {"approved": approved}

graph = one_node(review_queue)
config = {"configurable": {"thread_id": "queue"}}
out = graph.invoke({}, config, version="v2")
print("asked:", out.interrupts[0].value)
QUEUE.insert(0, "LL-11231 USD 667.00")      # Priya's, meanwhile
out = graph.invoke(Command(resume="yes"), config, version="v2")
print("asked:", out.interrupts[0].value)
out = graph.invoke(Command(resume="yes"), config, version="v2")
print("approved:", out.value["approved"])
