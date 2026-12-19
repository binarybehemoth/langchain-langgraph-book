"""Two nodes of one super-step ask at once."""
import operator
from collections import Counter
from typing import Annotated

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict


class Job(TypedDict, total=False):
    order_id: str
    done: Annotated[list[str], operator.add]

def ask(who: str):
    def node(state: Job) -> dict:
        starts[who] += 1
        answer = interrupt({"to": who,
                            "order_id": state["order_id"]})
        return {"done": [f"{who}: {answer}"]}
    return node

starts = Counter()
builder = StateGraph(Job)
for who in ("supervisor", "warehouse"):     # parallel branches
    builder.add_node(who, ask(who))
    builder.add_edge(START, who)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "LL-10877"}}
out = graph.invoke({"order_id": "LL-10877"}, config, version="v2")
print("asked:", [i.value["to"] for i in out.interrupts])
try:                                        # one plain answer
    graph.invoke(Command(resume="yes"), config)
except RuntimeError as e:
    print("RuntimeError:", str(e).split(",")[0])
first = out.interrupts[0]                   # the supervisor's
out = graph.invoke(Command(resume={first.id: "approved"}), config,
                   version="v2")
print("asked:", [i.value["to"] for i in out.interrupts],
      "| done:", out.value["done"])
rest = {i.id: "tent received" for i in out.interrupts}
out = graph.invoke(Command(resume=rest), config, version="v2")
print("done:", out.value["done"])
print("starts:", dict(starts))
