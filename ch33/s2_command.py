"""Command: one node writes the label and picks the desk."""
import textwrap
from typing import Literal

from langgraph.errors import InvalidUpdateError
from langgraph.graph import START, StateGraph
from langgraph.types import Command

from ch33.s1_branch import DESKS, REPLIES, Ticket


def build(node, *extra_edge):
    """triage, then the two desks of s1_branch.py."""
    builder = StateGraph(Ticket).add_node("triage", node)
    for desk, reply in REPLIES.items():
        builder.add_node(desk, lambda _, r=reply: {"reply": r})
    builder.add_edge(START, "triage")
    if extra_edge:
        builder.add_edge(*extra_edge)
    return builder.compile()


Desk = Literal["refund_desk", "general_desk"]

def triage(state: Ticket) -> Command[Desk]:
    refund = "refund" in state["text"].lower()
    label = "refund" if refund else "other"
    return Command(update={"label": label},       # the data
                   goto=DESKS[label])             # the route

def plain(state: Ticket):                 # the same, unannotated
    return triage(state)

ticket = {"text": "Refund please, LL-10423."}
out = build(triage).invoke(ticket)
print(out["label"], "|", out["reply"])
for node in (triage, plain):
    drawn = [e.target for e in build(node).get_graph().edges
             if e.source == "triage"]
    print(f"{node.__name__} is drawn as triage -> {drawn}")
try:                                      # goto plus a fixed edge
    build(triage, "triage", "general_desk").invoke(ticket)
except InvalidUpdateError as e:
    first = str(e).splitlines()[0]
    print(textwrap.fill(f"{type(e).__name__}: {first}", 66))
