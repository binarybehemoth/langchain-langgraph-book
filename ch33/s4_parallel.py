"""Three lookups of 0.5 s each: in a row, and side by side."""
import asyncio
import operator
import time
from typing import Annotated

from typing_extensions import TypedDict

import larch
from langgraph.graph import START, StateGraph
from larch import clock


class Answer(TypedDict, total=False):
    found: Annotated[list[str], operator.add]


NAMES = ("read_order", "read_policy", "read_history")

def build(kind: str, in_a_row: bool = False):
    nodes = [lookup(name, kind) for name in NAMES]
    builder = StateGraph(Answer)
    if in_a_row:
        builder.add_sequence(nodes).add_edge(START, NAMES[0])
        return builder.compile()
    for node in nodes:                   # three edges from START
        builder.add_node(node).add_edge(START, node.__name__)
    return builder.compile()

def run_async(kind: str) -> dict:
    return asyncio.run(build(kind).ainvoke({}))

def lookup(name: str, kind: str):
    found = {"found": [name.removeprefix("read_")]}
    def sync(state: Answer) -> dict:     # a 0.5 s request
        clock.sleep(0.5, real=True, scale=1.0)
        return found
    async def awaits(state: Answer) -> dict:
        await clock.asleep(0.5, real=True, scale=1.0)
        return found
    async def blocks(state: Answer) -> dict:
        return sync(state)               # a blocking call inside
    node = dict(sync=sync, awaits=awaits, blocks=blocks)[kind]
    node.__name__ = name
    return node

RUNS = {"in a row": lambda: build("sync", True).invoke({}),
        "sync nodes": lambda: build("sync").invoke({}),
        "async, awaits": lambda: run_async("awaits"),
        "async, blocks": lambda: run_async("blocks")}
if __name__ == "__main__":
    for label, run in RUNS.items():
        larch.reset()
        start = time.perf_counter()
        found = run()["found"]
        wall = time.perf_counter() - start
        print(f"{label:13}  wall {wall:.1f} s,",
              f"virtual {clock.elapsed():.1f} s:",
              " ".join(found))
