"""The same loop, ended by its state before the limit ends it."""
import larch
from langgraph.graph import END, START, StateGraph
from langgraph.managed import RemainingSteps

from ch33.s3_loop import Note, check, write

SAFE = "LL-12006 is late. A colleague will write to you today."

class Budgeted(Note):
    remaining_steps: RemainingSteps       # filled by the engine

def again(state: Budgeted) -> str:
    if state["ok"]:
        return END
    if state["rounds"] >= 3 or state["remaining_steps"] < 3:
        return "give_up"                  # no room for a round
    return "write"

def give_up(state: Budgeted) -> dict:
    return {"draft": SAFE}

builder = StateGraph(Budgeted).add_sequence([write, check])
builder.add_node(give_up).add_edge(START, "write")
builder.add_conditional_edges("check", again,
                              ["write", "give_up", END])
graph = builder.compile()

if __name__ == "__main__":
    for config in ({}, {"recursion_limit": 6}):
        larch.reset()
        out = graph.invoke({}, config)          # no exception
        name = config or "default limit"
        print(f"{name}: {out['rounds']} drafts,",
              f"safe reply sent: {out['draft'] == SAFE}")
