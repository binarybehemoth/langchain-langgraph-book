"""Five changes to the graph while a thread waits before act."""
import operator
from typing import Annotated

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from larch import shop
from typing_extensions import TypedDict

from ch35.flow import Refund, act, build, decide, lookup, route


class Noted(Refund, total=False):       # a key added
    note: str

class Lean(TypedDict, total=False):     # "decision" removed
    order_id: str
    amount: float
    approved_by: str
    log: Annotated[list[str], operator.add]

class Joined(TypedDict, total=False):   # "log" becomes a string
    order_id: str
    amount: float
    decision: str
    approved_by: str
    log: Annotated[str, operator.add]

def act_joined(state) -> dict:          # writes the new kind of log
    act(state)
    return {"log": "act;"}

def notify(state) -> dict:              # a node added after act
    return {"log": ["notify"]}

def v2(state=Refund, act_as="act", act_fn=act, then=None):
    """Version 2 of the graph, with one change."""
    g = StateGraph(state)
    g.add_sequence([lookup, decide]).add_edge(START, "lookup")
    g.add_node(act_as, act_fn)
    g.add_conditional_edges("decide", route,
                            {"act": act_as, END: END})
    if then:
        g.add_node(then).add_edge(act_as, then.__name__)
    return g.compile(checkpointer=SAVER)

SAVER = InMemorySaver()
CHANGES = {"key added": dict(state=Noted),
           "key removed": dict(state=Lean),
           "node renamed": dict(act_as="refund"),   # was "act"
           "node added": dict(then=notify),
           "reducer changed": dict(state=Joined,
                                   act_fn=act_joined)}
for change, kwargs in CHANGES.items():
    larch.reset()
    cfg = {"configurable": {"thread_id": change}}
    build(SAVER).invoke({"order_id": "LL-10423"}, cfg,
                        interrupt_before=["act"])   # v1 waits
    graph = v2(**kwargs)
    try:
        result = "+".join(graph.invoke(None, cfg)["log"])
    except Exception as e:
        result = type(e).__name__
    refunds = len(shop.default().ledger("LL-10423"))
    print(f"{change:16}{result:26} refunds: {refunds}")
