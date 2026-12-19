"""Branches of different length, and three ways to join them."""
import operator
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph


class Work(TypedDict, total=False):
    log: Annotated[list[str], operator.add]


def step(name: str):
    def node(state: Work) -> dict:
        return {"log": [name]}
    node.__name__ = name
    return node

def build(join: str, branches=("order", "track")):
    builder = StateGraph(Work)
    for name in ("order", "track", "trace"):
        builder.add_node(step(name))
    builder.add_node(step("reply"), defer=(join == "defer"))
    builder.add_conditional_edges(START, lambda s: list(branches),
                                  ["order", "track"])
    builder.add_edge("track", "trace")    # the longer branch
    if join == "waiting edge":
        builder.add_edge(["order", "trace"], "reply")
    else:
        builder.add_edge("order", "reply")
        builder.add_edge("trace", "reply")
    return builder.compile()

if __name__ == "__main__":
    for join in ("two edges", "waiting edge", "defer"):
        both = build(join).invoke({})["log"]
        alone = build(join, ["order"]).invoke({})["log"]
        print(f"{join:12} {' '.join(both):30}|",
              f"order alone: reply x{alone.count('reply')}")
