"""A run paused inside the refund desk, read and resumed."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt

import larch
from larch import shop
from ch39.s2_shared import Desk, Help, price


def get_orders() -> int:                 # service calls so far
    return sum(a["service"] == "get_order"
               for a in shop.default().audit())


class Approval(Desk, total=False):
    approved_by: str                     # a staff id, private

def approve(state: Approval) -> dict:    # pauses the whole run
    who = interrupt(f"Approve USD {state['amount']:.2f}?")  # 37.2
    return {"approved_by": who}

def act(state: Approval) -> dict:        # money moves here
    shop.refund_order(state["order_id"], state["amount"],
                      "cracked pole",
                      approved_by=state["approved_by"])
    return {"log": ["refunded"]}

desk = (StateGraph(Approval).add_sequence([price, approve, act])
        .add_edge(START, "price").compile())
graph = (StateGraph(Help).add_node("refund_desk", desk)
         .add_edge(START, "refund_desk")
         .compile(checkpointer=InMemorySaver()))

larch.reset()
cfg = {"configurable": {"thread_id": "LL-10877"}}
graph.invoke({"order_id": "LL-10877"}, cfg)        # pauses
outer = graph.get_state(cfg)
print("paused at:", outer.next, "| task state:",
      type(outer.tasks[0].state).__name__)
inner = graph.get_state(cfg, subgraphs=True).tasks[0].state
ns = inner.config["configurable"]["checkpoint_ns"]
print("inside: amount", inner.values["amount"], "| next",
      inner.next, "|", ns.split(":")[0] + ":<task id>")
out = graph.invoke(Command(resume="ST-03"), cfg)
print("resumed:", out["log"], "| after:",
      graph.get_state(cfg, subgraphs=True).tasks,
      "| get_order calls:", get_orders())

# The same desk called from a node function (not printed).
entered = []
def call_desk(state: Help) -> dict:
    entered.append(1)                    # runs again on resume
    out = desk.invoke({"order_id": state["order_id"]})
    return {"log": out["log"]}

larch.reset()
wrapped = (StateGraph(Help).add_node(call_desk)
           .add_edge(START, "call_desk")
           .compile(checkpointer=InMemorySaver()))
wrapped.invoke({"order_id": "LL-10877"}, cfg)
wrapped.invoke(Command(resume="ST-03"), cfg)
print("node function: entered", len(entered), "times,",
      "get_order calls:", get_orders())
