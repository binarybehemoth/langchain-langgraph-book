"""The Gear Lab's warranty desk: plain code, run by another team.

No model: two nodes and one question when the fault is unknown.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


class Case(TypedDict, total=False):
    sku: str
    fault: str
    verdict: str


def inspect(state: Case) -> dict:
    if state["fault"] == "unknown":
        return {"fault": interrupt("What exactly is broken?")}
    return {}


def decide(state: Case) -> dict:
    if "igniter" in state["fault"]:
        return {"verdict": "under warranty; ship part IGN-2"}
    if state["fault"] == "bench test":
        raise RuntimeError("the test bench is offline")
    return {"verdict": "wear and tear; offer a paid repair"}


lab = (StateGraph(Case)
       .add_node(inspect).add_node(decide)
       .add_edge(START, "inspect").add_edge("inspect", "decide")
       .add_edge("decide", END)
       .compile(name="lab"))
