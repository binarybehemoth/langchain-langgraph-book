"""interrupt() in a node, the pause, and the resume."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict


class Ask(TypedDict, total=False):
    order_id: str
    amount: float
    answer: dict

def approve(state: Ask) -> dict:
    print("approve: starts")
    answer = interrupt({"order_id": state["order_id"],
                        "amount": state["amount"]})
    return {"answer": answer}

builder = StateGraph(Ask)
builder.add_node("approve", approve)
builder.add_edge(START, "approve")
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "LL-10877"}}
out = graph.invoke({"order_id": "LL-10877", "amount": 349.0},
                   config)
pause = out["__interrupt__"][0]         # default version: a key
print(pause.value, len(pause.id))
snap = graph.get_state(config)          # read from the saver
print(snap.next, snap.tasks[0].interrupts[0].id == pause.id)
out = graph.invoke(Command(resume={"approved": True}), config,
                   version="v2")
print(out.value["answer"], out.interrupts)
