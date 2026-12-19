"""Two desks as nodes of one graph; a tool moves the customer."""
from textwrap import shorten

from langchain.agents import create_agent
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from typing_extensions import NotRequired

import larch
from larch.cost import Budget
from larch.models import call, scripted
from larch.shop.tools import make_tools
from larch.show import fmt_call


class Desk(MessagesState):
    active: NotRequired[str]          # who holds the customer


def handoff(to: str, about: str):      # a tool per target agent
    @tool(f"transfer_to_{to}", description=about)
    def transfer(runtime: ToolRuntime) -> Command:
        asked = runtime.state["messages"][-1]   # holds this call
        done = ToolMessage(f"Transferred to {to}.",
                           tool_call_id=runtime.tool_call_id)
        return Command(goto=to, graph=Command.PARENT,
                       update={"active": to,
                               "messages": [asked, done]})
    return transfer


larch.reset()
get_order, refund_order = make_tools(
    names=("get_order", "refund_order"))
ORDERS = "You answer order questions."
MONEY = "You refund up to USD 100."
orders = create_agent(scripted(
        call("get_order", order_id="LL-10423"),
        call("transfer_to_money")),
    [get_order, handoff("money", "Refunds and returns.")],
    system_prompt=ORDERS, name="orders")
money = create_agent(scripted(
        call("refund_order", order_id="LL-10423", amount=54.0,
             reason="defective igniter"),
        "Done: USD 54.00 goes back to your card.",
        "Within 5 business days of today."),
    [refund_order, handoff("orders", "Order questions.")],
    system_prompt=MONEY, name="money")
graph = StateGraph(Desk)
graph.add_node("orders", orders, destinations=("money",))
graph.add_node("money", money, destinations=("orders",))
graph.add_conditional_edges(
    START, lambda state: state.get("active", "orders"),
    ["orders", "money"])
graph.add_edge("orders", END)
graph.add_edge("money", END)
front = graph.compile(checkpointer=InMemorySaver())

spent = Budget()                       # counts calls and tokens
cfg = {"configurable": {"thread_id": "maya-1"},
       "callbacks": [spent]}
for said in ("My Spark 2 stove from LL-10423 is defective. "
             "Refund it. maya.ortiz@fernmail.example",
             "When will I see the money?"):
    out = front.invoke({"messages": [("user", said)]}, cfg)
for m in out["messages"]:
    text = m.text or fmt_call(m.tool_calls[0])
    who = m.name if m.type == "ai" else ""   # which agent spoke
    print(f"{m.type:5} {who:6}", shorten(text, 52))
print(f"active: {out['active']} | {spent.calls} model calls, "
      f"{spent.input_tokens:,} input tokens")
