"""A workflow in which code checks identity and moves money."""
import re

from langchain.agents import AgentState
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from typing_extensions import NotRequired

import larch
from larch import shop
from larch.models import get_model
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent

LIMIT = 100.00                     # hb-042: above it, a person
HELP = ("You help customers of Larch & Lantern with refunds. "
        "Code checks identity and refund limits.")


class Case(MessagesState):
    order: NotRequired[dict]           # set by code, read by all
    refund: NotRequired[dict]          # asked for by the agent


class AgentCase(AgentState):           # the keys the agent shares
    order: NotRequired[dict]
    refund: NotRequired[dict]


@tool(return_direct=True)              # ends the agent's loop
def refund_order(amount: float, reason: str,
                 runtime: ToolRuntime) -> Command:
    """Refund an amount of this order (the shop checks limits)."""
    asked = {"amount": amount, "reason": reason}
    return Command(update={"refund": asked, "messages": [
        ToolMessage(f"Refund of USD {amount:.2f} requested.",
                    tool_call_id=runtime.tool_call_id)]})


def verify(state: Case) -> Command:    # hb-043, in code
    said = state["messages"][-1].text
    ids = re.findall(r"LL-\d{5}", said)
    mails = re.findall(r"[\w.+-]+@[\w-]+\.\w+", said.lower())
    try:
        order = shop.get_order(ids[0])
    except (IndexError, shop.ServiceError):    # none, or unknown
        order = {}
    if mails and order.get("email") == mails[0]:
        return Command(goto="agent", update={"order": order})
    return Command(goto=END, update={"messages": [
        AIMessage("Please send the order id and its email.")]})


def pay(state: Case) -> dict:          # hb-042, in code
    asked, order = state.get("refund"), state["order"]
    if not asked:
        return {}
    oid, amount = order["order_id"], asked["amount"]
    if amount <= LIMIT:
        shop.refund_order(oid, amount, asked["reason"],
                          idempotency_key=f"{oid}-agent")
        note = f"USD {amount:.2f} is on its way back."
    else:
        ticket = shop.create_ticket(
            order["email"], f"Refund approval {oid}",
            f"USD {amount:.2f}: {asked['reason']}", "high")
        note = f"A supervisor will review {ticket['ticket_id']}."
    return {"messages": [AIMessage(note)]}


def build(model=None):
    tools = [*make_tools(names=("get_order", "search_handbook",
                                "create_ticket")), refund_order]
    agent = build_agent(model or get_model(), tools=tools,
                        system_prompt=HELP,
                        state_schema=AgentCase)
    graph = StateGraph(Case)
    graph.add_node("verify", verify, destinations=("agent", END))
    graph.add_node("agent", agent)
    graph.add_node("pay", pay)
    graph.add_edge(START, "verify")
    graph.add_edge("agent", "pay")
    graph.add_edge("pay", END)
    return graph.compile(name="refund_desk")


CASES = {
    "Maya, stove": "My Spark 2 stove from LL-10423 is broken, "
                   "refund it. maya.ortiz@fernmail.example",
    "wrong email": "Refund the stove on LL-10423, it's broken. "
                   "jonah.whitley@quartzpost.example",
    "Jonah, tent": "The pole hub on my Summit 3 tent cracked. "
                   "Refund the tent. LL-10877, "
                   "jonah.whitley@quartzpost.example"}

if __name__ == "__main__":
    for case, said in CASES.items():
        larch.reset()
        model = get_model()
        out = build(model).invoke({"messages": [("user", said)]})
        paid = [r["amount"] for r in shop.default().ledger()
                if r["created_at"] >= "2026-12-01"]
        print(f"{case:12}{model.calls} calls {str(paid):6}",
              out["messages"][-1].text)
