"""Table 36.3: the cost per step of each durability mode on a
SQLite file (a chain of 10 nodes, median of 20 runs; times vary
from machine to machine and run to run)."""
import operator
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path
from typing import Annotated

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

STEPS = 10


class Chain(TypedDict, total=False):
    n: int
    log: Annotated[list[str], operator.add]


def chain(work: float) -> StateGraph:
    builder, previous = StateGraph(Chain), START
    for i in range(STEPS):
        def node(state: Chain, i: int = i) -> dict:
            if work:
                time.sleep(work)        # a short service call
            return {"n": i, "log": [f"n{i}"]}
        builder.add_node(f"n{i}", node)
        builder.add_edge(previous, f"n{i}")
        previous = f"n{i}"
    return builder


def per_step(graph, mode: str | None) -> float:
    times = []
    for run in range(25):
        config = {"configurable": {"thread_id": f"{mode}-{run}"}}
        start = time.perf_counter()
        graph.invoke({"n": 0}, config, durability=mode)
        times.append(time.perf_counter() - start)
    return statistics.median(times[5:]) / STEPS * 1000


with tempfile.TemporaryDirectory(
        ignore_cleanup_errors=True) as folder:
    conn = sqlite3.connect(str(Path(folder) / "cost.sqlite"),
                           check_same_thread=False)
    for work in (0.0, 0.005):
        builder = chain(work)
        base = per_step(builder.compile(), None)
        saved = builder.compile(checkpointer=SqliteSaver(conn))
        extra = {mode: per_step(saved, mode) - base
                 for mode in ("sync", "async", "exit")}
        print(f"nodes of {work * 1000:.0f} ms: {base:.2f} ms/step;"
              " extra:", ", ".join(f"{m} {v:+.2f} ms"
                                   for m, v in extra.items()))
    conn.close()
