import operator
from typing import Annotated

from typing_extensions import TypedDict

from ch32.s1_collision import fan_out
from langgraph.errors import InvalidUpdateError
from langgraph.types import Overwrite


class Search(TypedDict, total=False):
    found: Annotated[list[str], operator.add]

def new_search(state: Search) -> dict:
    return {"found": Overwrite(["hb-048 Lost and Stuck Parcels"])}

def add_note(state: Search) -> dict:
    return {"found": ["note: customer called twice"]}

def clear(state: Search) -> dict:
    return {"found": Overwrite([])}

old = {"found": ["hb-001 Returns Policy"]}
for nodes in ([new_search], [add_note, new_search],
              [clear, add_note], [new_search, clear]):
    names = "+".join(n.__name__ for n in nodes)
    try:
        print(f"{names:20}", fan_out(Search, *nodes).invoke(old))
    except InvalidUpdateError as e:
        print(f"{names:20}", type(e).__name__)
