"""Five things a node may return, and what each does."""
import operator
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.errors import InvalidUpdateError
from langgraph.graph import START, StateGraph


class Ticket(TypedDict, total=False):
    text: str
    label: str
    log: Annotated[list[str], operator.add]  # appends (32.3)

RETURNS = {
    "partial": lambda state: {"label": "refund"},
    "nothing": lambda state: None,
    "typo": lambda state: {"lable": "refund"},
    "whole": lambda state: {**state, "label": "refund"},
    "text": lambda state: "refund",
}
for name, node in RETURNS.items():
    graph = (StateGraph(Ticket).add_node(name, node)
             .add_edge(START, name).compile())
    try:
        out = graph.invoke({"log": ["received"]})
        print(f"{name:8}", out)
    except InvalidUpdateError as e:
        message, link = str(e).splitlines()
        print(f"{name:8}", message)
        print(" " * 8, link.rsplit("/", 1)[1])   # the error code
