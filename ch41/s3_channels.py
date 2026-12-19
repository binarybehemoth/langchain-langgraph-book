"""The channels behind a graph, and the protocol they share."""
import operator
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    n: int
    log: Annotated[list[str], operator.add]

def note(name):
    return lambda state: {"log": [name]}

def c(state: State) -> dict:
    n = state.get("n", 0) + 1
    return {"n": n, "log": [f"c{n}"]}

def build(wait: bool = False) -> StateGraph:
    """START -> a, b -> c, which loops until n is 3, then d."""
    builder = StateGraph(State)
    builder.add_node("a", note("a")).add_node("b", note("b"))
    builder.add_node("c", c).add_node("d", note("d"), defer=wait)
    builder.add_edge(START, "a").add_edge(START, "b")
    if wait:                                  # a waiting edge
        builder.add_edge(["a", "b"], "c")
    else:                                     # two plain edges
        builder.add_edge("a", "c").add_edge("b", "c")
    builder.add_conditional_edges(
        "c", lambda s: "c" if s["n"] < 3 else "d", ["c", "d"])
    return builder.add_edge("d", END)

if __name__ == "__main__":
    graph = build(wait=True).compile()
    kinds = {}                                    # class -> names
    for name, channel in graph.channels.items():
        kinds.setdefault(type(channel).__name__, []).append(name)
    for kind, names in kinds.items():
        print(f"{kind}: {', '.join(names)}")
    join = graph.channels["join:a+b:c"].copy()    # by hand
    for writes in (["a"], [], ["b"]):
        print("update", writes, join.update(writes),
              "| available:", join.is_available())
    print("consume", join.consume(), "| available:",
          join.is_available(), "| checkpoint:", join.checkpoint())
