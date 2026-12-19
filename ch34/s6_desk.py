"""Code before the agent (identity) and after it (a trace)."""
import re
from typing import Literal

from langchain.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from larch.shop.tools import SUPPORT_NAMES, make_tools
from typing_extensions import NotRequired

from ch34.agent_graph import AgentGraphState, add_loop

ORDER = re.compile(r"LL-\d{5}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
FIND = ("SELECT order_id, email, status FROM orders "
        "WHERE order_id = ?")

class Desk(AgentGraphState):
    order: NotRequired[dict]            # written and read by code

def desk(model, shop):
    tools = make_tools(shop, names=SUPPORT_NAMES)
    def identity(state) -> Command[Literal["model", "__end__"]]:
        said = " ".join(m.text for m in state["messages"]
                        if m.type == "human")
        ids = ORDER.findall(said)
        typed = {e.lower() for e in EMAIL.findall(said)}
        rows = shop.query(FIND, ids[-1]) if ids else []
        if not rows:                    # no known order: no check
            return Command(goto="model")
        if not typed:
            return stop(f"Please send the email address you used "
                        f"for order {ids[-1]}.")
        if rows[0]["email"] not in typed:
            return stop(f"That email does not match order "
                        f"{ids[-1]}. Please check both.")
        return Command(goto="model", update={"order": rows[0]})
    builder = add_loop(StateGraph(Desk), model, tools,
                       done="trace")    # the model's end: trace
    builder.add_node(identity)
    builder.add_node("trace", trace_rule(tools))
    builder.add_edge(START, "identity").add_edge("trace", END)
    return builder.compile(name="desk")

def stop(text: str) -> Command:
    """Answer in code and end the run: the model never runs."""
    return Command(goto=END,
                   update={"messages": [AIMessage(text)]})

def trace_rule(tools):
    """After the loop: a stuck parcel always gets a ticket."""
    run = {t.name: t.invoke for t in tools}   # called by code

    def trace(state) -> dict:
        order, answer = state.get("order"), state["messages"][-1]
        ran = {m.name for m in state["messages"]
               if m.type == "tool"}
        if (not order or order["status"] != "shipped"
                or "create_ticket" in ran):
            return {}
        oid = order["order_id"]
        days = run["track_shipment"]({"order_id": oid})[
            "days_since_last_event"]
        if days < 5:
            return {}
        ticket = run["create_ticket"]({
            "email": order["email"], "priority": "high",
            "subject": f"Carrier trace for {oid}",
            "body": f"No scan for {days} days."})
        note = (f" Ticket {ticket['ticket_id']} asks the carrier"
                " for a trace (up to 3 business days).")
        return {"messages": [AIMessage(answer.text + note,
                                       id=answer.id)]}  # replaces

    return trace
