"""A pause before a refund: interrupt() in a node of its own."""
import textwrap

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt
from larch import shop
from larch.models import call, scripted
from larch.shop.tools import make_tools

larch.reset()
s = shop.open()                 # one shop: the tools write here
tools = make_tools(s, names=("get_order", "refund_order"))
price = next(i["unit_price"] for i in s.get_order("LL-10423")
             ["items"] if i["sku"] == "STV-3310")   # the stove
model = scripted(              # the scripted model's two replies
    call("refund_order", order_id="LL-10423", amount=price,
         reason="Defective igniter"),
    f"Done: USD {price:.2f} goes back to your card.")
bound = model.bind_tools(tools)

def call_model(state: MessagesState) -> dict:
    return {"messages": [bound.invoke(state["messages"])]}

def approve(state: MessagesState) -> dict:
    """A person approves every refund before it runs."""
    for pending in state["messages"][-1].tool_calls:
        if pending["name"] == "refund_order":
            print("approve: asking")     # watch it on resume
            if interrupt({"refund": pending["args"]}) != "yes":
                raise ValueError("refund not approved")
    return {}

builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("approve", approve)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition,
                              {"tools": "approve", END: END})
builder.add_edge("approve", "tools")
builder.add_edge("tools", "model")
graph = builder.compile(checkpointer=InMemorySaver())

maya = {"configurable": {"thread_id": "maya-1"}}
ask = ("The Spark 2 stove in LL-10423 does not light. Please "
       "refund it.")
out = graph.invoke({"messages": [("user", ask)]}, maya,
                   version="v2")
print(textwrap.fill(f"paused with {out.interrupts[0].value}", 66))
print("next:", graph.get_state(maya).next, "| ledger:",
      s.ledger(order_id="LL-10423"))

out = graph.invoke(Command(resume="yes"), maya, version="v2")
row = s.ledger(order_id="LL-10423")[0]
print("ledger:", {k: row[k] for k in ("refund_id", "amount")})
print(out.value["messages"][-1].text)
