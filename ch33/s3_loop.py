"""A draft-and-check loop whose check never passes."""
import textwrap

from typing_extensions import TypedDict

import larch
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from larch import clock
from larch.models import scripted


class Note(TypedDict, total=False):
    draft: str
    rounds: int
    ok: bool

model = scripted("Your parcel is on its way.", loop=True)

def write(state: Note) -> dict:
    reply = model.invoke("Write to Sofia Brandt about LL-12006.")
    rounds = state.get("rounds", 0) + 1
    return {"draft": reply.text, "rounds": rounds}

def check(state: Note) -> dict:          # wants the last scan
    return {"ok": "Salt Lake City" in state["draft"]}

def again(state: Note) -> str:
    return END if state["ok"] else "write"

builder = StateGraph(Note).add_sequence([write, check])
builder.add_edge(START, "write")
builder.add_conditional_edges("check", again, ["write", END])
graph = builder.compile()

if __name__ == "__main__":
    larch.reset()
    try:
        graph.invoke({})                  # no recursion_limit set
    except GraphRecursionError as e:
        print(textwrap.fill(str(e).splitlines()[0], 66))
    print(f"drafts: {model.calls:,} | model time:",
          f"{clock.elapsed() / 60:.0f} min (virtual)")
