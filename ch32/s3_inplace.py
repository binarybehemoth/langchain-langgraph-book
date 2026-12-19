"""A reducer that changes its left value in place (Pitfall, 32.3.3).

Every part of a stream_mode="values" run holds the same list object,
so all of them show the final list. The second graph uses a reducer
that returns a new list, and each part keeps its own value.
"""
import operator
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph


def extend(left: list, right: list) -> list:
    left.extend(right)                  # wrong: changes left
    return left


class InPlace(TypedDict, total=False):
    found: Annotated[list[str], extend]

class NewValue(TypedDict, total=False):
    found: Annotated[list[str], operator.add]

def a(state) -> dict:
    return {"found": ["a"]}

def b(state) -> dict:
    return {"found": ["b"]}

for schema in (InPlace, NewValue):
    builder = StateGraph(schema)
    builder.add_sequence([a, b])
    builder.add_edge(START, "a")
    parts = list(builder.compile().stream({"found": ["in"]},
                                          stream_mode="values"))
    print(f"{schema.__name__:8}", [p["found"] for p in parts])
