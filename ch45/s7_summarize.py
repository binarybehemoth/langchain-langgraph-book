"""Twelve turns in a 9,000-token window: input per call."""
import json
import re

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

import larch
from larch.models import call, scripted
from larch.shop.tools import make_tools

ORDERS = ["LL-10187", "LL-10652", "LL-11090", "LL-10423",
          "LL-11873", "LL-10877", "LL-11502", "LL-12006",
          "LL-11318", "LL-11764", "LL-10958", "LL-11231"]
SEEN = []                                # (kind, input tokens)

def rule(turn):
    said = turn.last_human
    if "Messages to summarize" in said:  # the summary request
        SEEN.append(("summary", turn.input_tokens))
        ids = sorted(set(re.findall(r"LL-\d{5}", said)))
        return "Asked about " + ", ".join(ids) + "."
    SEEN.append(("call", turn.input_tokens))
    if not turn.tool_results:
        order = re.search(r"LL-\d{5}", said).group()
        return call("get_order", order_id=order)
    o = json.loads(turn.tool_results[-1].text)
    return f"Order {o['order_id']} is {o['status']}."

larch.reset()
model = scripted(rule, loop=True, context_window=9_000)
agent = create_deep_agent(model, make_tools(names=("get_order",)),
                          checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "maya"}}
for turn, order in enumerate(ORDERS, 1):
    SEEN.clear()
    agent.invoke({"messages": [("user", f"And {order}?")]}, cfg)
    print(f"turn {turn:2}:", *(f"{n:,}" if kind == "call"
                               else f"[summary {n:,}]"
                               for kind, n in SEEN))
state = agent.get_state(cfg).values
print(len(state["messages"]), "messages in state; files:",
      *(path[:22] + "..." for path in state["files"]))
