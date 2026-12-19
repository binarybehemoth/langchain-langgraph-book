"""Every field of the Runtime and of its execution information,
printed from inside a run; the store reached from a node."""
from dataclasses import dataclass, fields
from textwrap import fill

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime, get_runtime
from langgraph.store.memory import InMemoryStore
from typing_extensions import TypedDict

import larch
from larch import shop
from larch.shop import Shop


@dataclass(frozen=True)
class Desk:
    shop: Shop
    customer_id: str                 # "1" is Maya Ortiz

class Job(TypedDict, total=False):
    order_id: str

def kinds(obj, show=()) -> str:      # "name=type" for each field
    out = []
    for f in fields(obj):
        v = getattr(obj, f.name)
        out.append(f"{f.name}=" + (repr(v) if f.name in show or
                                   v is None else type(v).__name__))
    return " ".join(out)

def log(text: str) -> None:          # not a node: no parameters
    info = get_runtime(Desk).execution_info
    node = info.checkpoint_ns.split(":")[0]
    print(f"[{info.thread_id} {node} #{info.node_attempt}]", text)

def carrier(state: Job, runtime: Runtime[Desk]) -> dict:
    shown = kinds(runtime.execution_info,
                  show=("thread_id", "node_attempt"))
    for text in ("Runtime: " + kinds(runtime),
                 "ExecutionInfo: " + shown):
        print(fill(text, 66, subsequent_indent=" "))
    ns = ("customers", runtime.context.customer_id)
    prefs = runtime.store.get(ns, "prefs")      # the store, 26.3
    log(f"preferred carrier: {prefs.value['carrier']}")
    return {}


store = InMemoryStore()
store.put(("customers", "1"), "prefs", {"carrier": "Bluejay Express"})
graph = (StateGraph(Job, context_schema=Desk).add_node(carrier)
         .add_edge(START, "carrier")
         .compile(checkpointer=InMemorySaver(), store=store))
larch.reset()
graph.invoke({"order_id": "LL-11873"},
             {"configurable": {"thread_id": "LL-11873"}},
             context=Desk(shop.open(), customer_id="1"))
