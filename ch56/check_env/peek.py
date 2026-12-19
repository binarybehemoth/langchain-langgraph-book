"""A graph that reports which planted variables the server sees.

Used by check_server_ctl.py only; it reports names, never values.
"""
import os

from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

PLANTED = ("CH56_PLANTED_TOKEN", "LANGSMITH_PROJECT",
           "CH56_HANDED_IN")


class Seen(TypedDict, total=False):
    names: list[str]
    tracing: str


def look(state: Seen) -> dict:
    return {"names": [n for n in PLANTED if n in os.environ],
            "tracing": os.environ.get("LANGSMITH_TRACING", "")}


graph = (StateGraph(Seen).add_node(look).add_edge(START, "look")
         .compile())
