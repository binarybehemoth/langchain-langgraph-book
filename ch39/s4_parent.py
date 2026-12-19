"""Command.PARENT: the refund desk hands the case back."""
import textwrap

from langgraph.errors import ParentCommand
from langgraph.graph import START, StateGraph
from langgraph.types import Command

import larch
from ch39.s2_shared import Desk, Help, close, price


def help_desk(*fixed_edge):
    """The help desk around `desk`; no edge leaves the desk."""
    builder = (StateGraph(Help)
               .add_node("refund_desk", desk,
                         destinations=("close", "supervisor"))
               .add_node("supervisor", lambda s: {"log": ["ST-03"]})
               .add_node(close).add_edge(START, "refund_desk")
               .add_edge("supervisor", "close"))
    if fixed_edge:                       # the trap, shown below
        builder.add_edge(*fixed_edge)
    return builder.compile()


def decide(state: Desk) -> Command:      # routes the PARENT graph
    if state["amount"] <= 100:
        return Command(graph=Command.PARENT, goto="close",
                       update={"decision": "refund",
                               "log": ["decided"]})
    note = f"USD {state['amount']:.2f} > 100"
    return Command(graph=Command.PARENT, goto="supervisor",
                   update={"decision": "ask",
                           "log": [note]})   # new entries only

desk = (StateGraph(Desk).add_sequence([price, decide])
        .add_edge(START, "price").compile())

larch.reset()
for order in ("LL-10423", "LL-10877"):
    print(order, help_desk().invoke({"order_id": order})["log"])
trap = help_desk("refund_desk", "close")     # plus a fixed edge
print("+ edge", trap.invoke({"order_id": "LL-10877"})["log"])
try:
    desk.invoke({"order_id": "LL-10877"})    # a graph, no parent
except ParentCommand as e:
    print(textwrap.fill(f"{type(e).__name__}: {e}", 66))
