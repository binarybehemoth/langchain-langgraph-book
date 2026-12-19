"""One slow node holds back a fast chain beside it."""
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import START, StateGraph


class State(TypedDict, total=False):
    done: Annotated[list[str], operator.add]


def node(name, seconds):
    def run(state):
        time.sleep(seconds)
        return {"done": [name]}
    return run


def chain():
    """Three nodes of 0.2 s, one after the other."""
    builder = StateGraph(State)
    for name in ("read", "check", "write"):
        builder.add_node(name, node(name, 0.2))
    builder.add_edge(START, "read")
    builder.add_edge("read", "check")
    builder.add_edge("check", "write")
    return builder


def measure(builder):
    builder.add_node("slow", node("slow", 1.0))
    builder.add_edge(START, "slow")
    started = time.perf_counter()
    done = builder.compile().invoke({})["done"]
    print(f"{time.perf_counter() - started:.1f} s  {done}")


measure(chain())               # three nodes beside "slow"
outer = StateGraph(State)      # one subgraph beside "slow"
outer.add_node("chain", chain().compile())
outer.add_edge(START, "chain")
measure(outer)
