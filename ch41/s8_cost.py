"""What a super-step costs: savers, state size, parallel tasks."""
import random
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Send

class State(TypedDict, total=False):
    n: int
    blob: str                     # a document kept in the state

def chain(saver=None, steps: int = 10):
    """steps nodes in a row, each changing n only."""
    builder, before = StateGraph(State), START
    for i in range(steps):
        builder.add_node(f"n{i}", lambda s, i=i: {"n": i})
        builder.add_edge(before, f"n{i}")
        before = f"n{i}"
    return builder.compile(checkpointer=saver)

def ms_per_step(graph, data, steps, runs=20, **kwargs) -> float:
    times = []
    for run in range(runs):
        cfg = {"configurable": {"thread_id": f"t{run}"}}
        start = time.perf_counter()
        graph.invoke(data, cfg, **kwargs)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000 / steps

def fan_out(tasks: int):
    """One step with tasks parallel Send tasks that do nothing."""
    builder = StateGraph(State).add_node("work", lambda s: {})
    builder.add_conditional_edges(
        START, lambda s: [Send("work", {})] * tasks, ["work"])
    return builder.compile()

random.seed(41)
folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
conn = sqlite3.connect(Path(folder.name) / "cost.sqlite",
                       check_same_thread=False)
print("one step of 10 trivial nodes, median of 20 runs")
print(f"  no saver       {ms_per_step(chain(), {}, 10):6.2f} ms")
print(f"  InMemorySaver  "
      f"{ms_per_step(chain(InMemorySaver()), {}, 10):6.2f} ms")
for mode in ("sync", "async", "exit"):
    cost = ms_per_step(chain(SqliteSaver(conn)), {}, 10,
                       durability=mode)
    print(f"  SQLite, {mode:6} {cost:6.2f} ms")
print("a document in the state, SQLite, sync, 5 steps")
for label, size in (("1 KB", 10**3), ("100 KB", 10**5),
                    ("10 MB", 10**7)):
    graph = chain(SqliteSaver(conn), steps=5)
    cost = ms_per_step(graph, {"blob": "x" * size}, 5, runs=3,
                       durability="sync")
    row = conn.execute("SELECT max(length(checkpoint)) "
                       "FROM checkpoints").fetchone()[0]
    conn.execute("DELETE FROM checkpoints")
    conn.execute("DELETE FROM writes")
    conn.commit()
    print(f"  {label:7}{cost:9.2f} ms per step,{row:12,} bytes"
          " a row")
print("parallel tasks in one step, no saver")
for tasks in (10, 100, 1000):
    cost = ms_per_step(fan_out(tasks), {}, tasks, runs=5)
    print(f"  {tasks:5} tasks {cost:8.3f} ms per task")
conn.close()
folder.cleanup()
