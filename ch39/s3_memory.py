"""The three checkpointer settings of a subgraph, two runs."""
import operator
from collections import Counter
from typing import Annotated

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict


class Help(TypedDict, total=False):      # the parent's state
    order_id: str
    note: str

class Check(TypedDict, total=False):     # a repeat-request check
    order_id: str
    seen: Annotated[list[str], operator.add]   # private
    note: str

def spaces(saver, cfg) -> str:           # the child's namespaces
    found = Counter(c.config["configurable"]["checkpoint_ns"]
                    for c in saver.list(cfg))
    found.pop("", None)                  # "" is the parent's
    names = {ns.split(":")[0] + ":<task id>" * (":" in ns)
             for ns in found}
    return (f"{len(found)} x {', '.join(names) or '-'}, "
            f"{sum(found.values())} checkpoints")


def remember(state: Check) -> dict:
    seen = [*state.get("seen", []), state["order_id"]]
    return {"seen": [state["order_id"]], "note": ", ".join(seen)}

for mode in (None, True, False):         # compile(checkpointer=)
    check = (StateGraph(Check).add_node(remember)
             .add_edge(START, "remember")
             .compile(checkpointer=mode))
    graph = (StateGraph(Help).add_node("check", check)
             .add_edge(START, "check")
             .compile(checkpointer=(saver := InMemorySaver())))
    cfg = {"configurable": {"thread_id": "maya.ortiz"}}
    for order in ("LL-10423", "LL-10652"):  # two runs, one thread
        note = graph.invoke({"order_id": order}, cfg)["note"]
    print(f"{mode!s:5} {note:18} {spaces(saver, cfg)}")
