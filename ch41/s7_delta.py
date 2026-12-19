"""A long message list saved whole, and saved as deltas."""
import operator
import random
import statistics
import time
from typing import Annotated

from typing_extensions import TypedDict

from langchain_core.messages import AIMessage
from langgraph.channels import DeltaChannel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from larch import shop

STEPS = 190

def append_all(messages: list, writes: list) -> list:
    """A batch reducer: the old list, then every write since."""
    return [*messages, *(m for batch in writes for m in batch)]

class Delta(TypedDict, total=False):
    n: int
    messages: Annotated[list, DeltaChannel(append_all,
                                           snapshot_frequency=50)]

class Whole(TypedDict, total=False):
    n: int
    messages: Annotated[list, operator.add]

def turn(state: dict) -> dict:          # one reply of 300 bytes
    n = state.get("n", 0) + 1
    text = f"Reply {n} to Maya Ortiz: " + "x" * 276
    return {"n": n, "messages": [AIMessage(text, id=f"m{n}")]}

def run(schema) -> dict:
    """One thread of STEPS turns on SQLite; what it stored."""
    random.seed(41)                 # fixes the version strings
    db = shop.cache_dir() / f"ch41-{schema.__name__}.sqlite"
    with SqliteSaver.from_conn_string(str(db)) as saver:
        builder = StateGraph(schema).add_node("turn", turn)
        builder.add_edge(START, "turn").add_conditional_edges(
            "turn", lambda s: END if s["n"] == STEPS else "turn",
            ["turn", END])
        graph = builder.compile(checkpointer=saver)
        cfg = {"configurable": {"thread_id": "maya"}}
        graph.invoke({}, cfg)
        sql = saver.conn.execute
        query = ("SELECT length(checkpoint) FROM checkpoints "
                 "ORDER BY checkpoint_id")
        rows = [size for size, in sql(query)]   # bytes per row
        times = []
        for _ in range(20):                 # median of 20 reads
            start = time.perf_counter()
            count = len(graph.get_state(cfg).values["messages"])
            times.append(time.perf_counter() - start)
        read_ms = statistics.median(times) * 1000
        newest = sql("SELECT max(checkpoint_id) FROM checkpoints")
        keep = newest.fetchone()[0]       # a hand-written prune
        for table in ("checkpoints", "writes"):
            sql(f"DELETE FROM {table} WHERE checkpoint_id != ?",
                (keep,))
        saver.conn.commit()
        state = graph.get_state(cfg).values
        left = len(state.get("messages", []))
    for path in db.parent.glob(db.name + "*"):    # -wal, -shm
        path.unlink()
    return {"rows": rows, "count": count, "read_ms": read_ms,
            "left": left}

if __name__ == "__main__":
    whole, delta = run(Whole), run(Delta)
    print("step         row, whole     row, delta")
    for step in (1, 50, 51, 150, 151, 190):
        print(f"{step:4}{whole['rows'][step + 1]:19,}"
              f"{delta['rows'][step + 1]:15,}")
    pair = lambda f: f"{f(whole):>15}{f(delta):>15}"
    print("rows in all" + pair(
        lambda o: f"{sum(o['rows']) / 1e6:.2f} MB"))
    print(f"read {whole['count']:<6}" + pair(
        lambda o: f"{o['read_ms']:.1f} ms"))
    print("keep latest" + pair(lambda o: f"{o['left']} left"))
