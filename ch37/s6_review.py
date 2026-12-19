"""Review a tool call with review_node of ch34.agent_graph."""
import textwrap

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from larch import shop
from larch.models import get_model

from ch34.agent_graph import build

ASK = {"messages": [("user", "The Spark 2 stove of order "
                     "LL-10423 does not light. Please refund "
                     "it. maya.ortiz@fernmail.example")]}
NOTE = "Offer a replacement stove first."

for kind in ("approve", "edit", "reject"):
    larch.reset()
    graph = build(get_model(), review=("refund_order",),
                  checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": kind}}
    graph.invoke(ASK, config)                   # pauses at review
    if kind == "edit":                      # same id: replaced
        ai = graph.get_state(config).values["messages"][-1]
        call = ai.tool_calls[0]
        call["args"]["reason"] = "igniter defective (T-10397)"
        graph.update_state(config, {"messages": [ai]})
    answer = {"approved": kind != "reject", "note": NOTE}
    out = graph.invoke(Command(resume=answer), config)
    paid = [r["reason"]
            for r in shop.default().ledger("LL-10423")]
    print(f"{kind}: refunded {paid}")
    if kind == "reject":                        # what Maya reads
        print(textwrap.fill(out["messages"][-1].text, 66,
                            initial_indent="  ",
                            subsequent_indent="  "))
