"""What a border costs: the same three steps, four ways."""
import time

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict


class N(TypedDict):
    n: int

def one(s: N): return {"n": s["n"] + 1}
def two(s: N): return {"n": s["n"] + 1}
def three(s: N): return {"n": s["n"] + 1}

def chain(saver=None):                   # three nodes in a row
    return (StateGraph(N).add_sequence([one, two, three])
            .add_edge(START, "one").compile(checkpointer=saver))

def nested(node, saver):                 # a parent of one node
    return (StateGraph(N).add_node("steps", node)
            .add_edge(START, "steps").compile(checkpointer=saver))

child = chain()
def wrapped(s: N):                       # the graph in a function
    return {"n": child.invoke({"n": s["n"]})["n"]}

def function(s: N):                      # no graph inside
    return three(two(one(s)))

FORMS = {"three nodes": chain,
         "shared keys": lambda saver: nested(child, saver),
         "node function": lambda saver: nested(wrapped, saver),
         "plain function": lambda saver: nested(function, saver)}

def per_run(graph, runs=300) -> float:   # milliseconds
    cfg = lambda i: {"configurable": {"thread_id": f"t{i}"}}
    graph.invoke({"n": 0}, cfg(-1))      # warm up
    start = time.perf_counter()
    for i in range(runs):
        assert graph.invoke({"n": 0}, cfg(i))["n"] == 3
    return (time.perf_counter() - start) * 1000 / runs

for label, make in FORMS.items():
    saver = InMemorySaver()
    saved_ms, bare_ms = per_run(make(saver)), per_run(make(None))
    one_run = {"configurable": {"thread_id": "t0"}}
    saved = sum(1 for _ in saver.list(one_run))
    print(f"{label:14} {saved_ms:4.1f} ms, {bare_ms:4.1f} ms",
          f"without saver, {saved} checkpoints")
