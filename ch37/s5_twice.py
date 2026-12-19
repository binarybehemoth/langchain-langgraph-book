"""The node starts again: what runs before interrupt() repeats."""
from collections import Counter

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from larch import shop
from larch.show import table
from typing_extensions import TypedDict

JONAH = "jonah.whitley@quartzpost.example"
starts = Counter()


class Tent(TypedDict, total=False):
    inline: bool                # effects inside the asking node?
    key: bool                   # an idempotency key on it?
    answer: str


def tell(state: Tent) -> dict:      # the effects, own node
    if not state["inline"]:
        effects(state["key"])
    return {}


def graph_of_tell_then_ask():       # START -> tell -> ask
    builder = StateGraph(Tent)
    builder.add_node("tell", tell)
    builder.add_node("ask", ask)
    builder.add_edge(START, "tell")
    builder.add_edge("tell", "ask")
    return builder.compile(checkpointer=InMemorySaver())


def effects(key: bool) -> None:     # pay USD 100.00, tell Jonah
    s = shop.default()
    s.refund_order("LL-10877", 100.0, "first part, within limit",
                   idempotency_key="refund:LL-10877:part" if key
                   else None)
    s.send_email(JONAH, "Your refund", "USD 100.00 now, the rest"
                 " after a supervisor's approval.")

def ask(state: Tent) -> dict:
    starts["ask"] += 1
    if state["inline"]:
        effects(state["key"])
    return {"answer": interrupt("Approve USD 249.00 more?")}

graph, rows = graph_of_tell_then_ask(), []
for name, inline, key in (("effects, then ask", True, False),
                          ("the same, with a key", True, True),
                          ("effects in own node", False, False)):
    larch.reset()                   # a fresh shop for each
    starts.clear()
    config = {"configurable": {"thread_id": name}}
    graph.invoke({"inline": inline, "key": key}, config)
    graph.invoke(Command(resume="yes"), config)
    s = shop.default()
    rows.append([name, starts["ask"], len(s.ledger("LL-10877")),
                 len(s.outbox())])
table(rows, ["variant", "ask starts", "refunds", "emails"])
