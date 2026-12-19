"""The shop's team: three desks behind tools, one supervisor."""
import os
from typing import Annotated

from langchain.agents import create_agent
from langchain.tools import tool
from larch.models import call, get_model, scripted
from larch.shop.tools import make_tools
from larch.sim import INTENT_TOPICS, RouterPolicy, classify

from ch21.support_agent import build_agent

TEAMS = {                                # desk -> its tools
    "orders": ("get_order", "track_shipment", "get_customer",
               "list_orders", "create_ticket", "send_email"),
    "money": ("get_order", "track_shipment", "refund_order",
              "create_return", "create_ticket"),
    "catalog": ("search_products", "get_product", "check_stock",
                "search_handbook"),
}
BOSS = ("You are the front desk of Larch & Lantern. Pass each "
        "request to one desk, with the customer's order id and "
        "email, and give the customer the desk's answer.")

def specialist(name, shop=None, model=None, **kwargs):
    """The support agent of 21.2 with one desk's tools."""
    tools = make_tools(shop, names=TEAMS[name])
    return build_agent(model, tools=tools, name=name, **kwargs)


ABOUT = {                    # all the supervisor's model is told
    "orders": "Orders desk: order status, tracking, late parcels,"
              " accounts, complaints and email copies.",
    "money": "Money desk: refunds, returns and exchanges of items"
             " from an order.",
    "catalog": "Catalog desk: products, stock, and policy"
               " questions answered from the handbook.",
}
REQUEST = Annotated[str, "The customer's request in their own "
                    "words, with the order id and the email"]

def as_tool(agent, name, description):
    """Put an agent behind a tool: a request in, an answer out."""
    @tool(f"ask_{name}", description=description)
    def ask(request: REQUEST) -> str:
        out = agent.invoke({"messages": [("user", request)]})
        return out["messages"][-1].text   # the last message only
    return ask

def build(shop=None, seed=None):
    """The supervisor: an agent whose tools are agents."""
    model = get_model(seed=seed)         # the desks' model
    desks = [as_tool(specialist(n, shop, model), n, ABOUT[n])
             for n in TEAMS]
    return create_agent(boss_model(seed), desks,
                        system_prompt=BOSS, name="supervisor")


def pick(said, about):
    """The desk whose name and description share most words with
    the request and with its intent, as the simulator reads it."""
    intent, _ = classify(said)
    words = RouterPolicy({k: (d,) for k, d in about.items()})
    return words.route(f"{said} {INTENT_TOPICS[intent]}")

def supervise(turn):                     # a Turn of larch.models
    """A rule in place of the supervisor's model."""
    if turn.tool_results:                # a desk has answered:
        return turn.tool_results[-1].text    # relay its answer
    said = " ".join(m.text for m in turn.messages
                    if m.type == "human")
    about = {t["function"]["name"]: t["function"]["description"]
             for t in turn.tools}        # names and descriptions
    return call(pick(said, about), request=said)

def boss_model(seed=None):
    """The reader's model if LARCH_MODEL is set, else the rule."""
    if os.environ.get("LARCH_MODEL"):
        return get_model(seed=seed)
    return scripted(supervise, loop=True)


ASK = {"S1": "Where is my order LL-12006? It has not moved for a"
             " week. sofia.brandt@mailhaven.example",
       "S2": "The stove in my order LL-10423 arrived broken. "
             "Refund please. maya.ortiz@fernmail.example",
       "stock": "Is the Larch Line Summit 3 Tent in stock?"}
