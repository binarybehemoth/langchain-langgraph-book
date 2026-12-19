"""The shop's front desk in four designs: build(shop, seed)."""
from typing import Literal

from langchain.agents import AgentState
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from larch.models import get_model
from larch.shop.tools import make_tools
from pydantic import BaseModel
from typing_extensions import NotRequired

from ch21.support_agent import build_agent
from ch43.team import ABOUT, TEAMS
from ch43.team import build as supervisor   # 43's team, unchanged


def single(shop=None, seed=None):
    """21.2: one agent with all twelve tools."""
    return build_agent(get_model(seed=seed), shop=shop)


def desk(name, shop, model, extra=(), **kwargs):
    """The support agent of 21.2 with one desk's tools."""
    tools = make_tools(shop, names=TEAMS[name]) + list(extra)
    return build_agent(model, tools=tools, name=name, **kwargs)


INTENTS = {                      # what the customer wants -> desk
    "refund_request": "money", "return_request": "money",
    "policy_question": "catalog", "product_search": "catalog",
    "stock": "catalog", "tracking": "orders",
    "order_status": "orders", "account_lookup": "orders",
    "complaint": "orders", "chitchat": "orders",
    "other": "orders"}


class Route(BaseModel):
    """The customer's intent, nothing else."""
    intent: Literal[tuple(INTENTS)]


def classifier(model):                 # -> a routing function
    reader = model.with_structured_output(Route)

    def route(state: MessagesState) -> str:
        said = "\n".join(m.text for m in state["messages"]
                         if m.type == "human")
        try:
            return INTENTS[reader.invoke(said).intent]
        except Exception:           # unreadable output: default
            return "orders"         # desk with the widest tools
    return route


def router(shop=None, seed=None):
    """44.2.1: classify every turn, then one desk answers."""
    model = get_model(seed=seed)
    graph = StateGraph(MessagesState)
    for name in TEAMS:
        graph.add_node(name, desk(name, shop, model))
        graph.add_edge(name, END)
    graph.add_conditional_edges(START, classifier(model),
                                list(TEAMS))
    return graph.compile(name="router")


class Front(MessagesState):
    active: NotRequired[str]      # who holds the customer
    hops: NotRequired[int]        # transfers in this turn


class HopState(AgentState):       # lets a desk read the counter
    hops: NotRequired[int]


def handoff(to, about, limit=2):
    """A transfer that carries the history minus the transfer."""
    @tool(f"transfer_to_{to}", description=about)
    def transfer(runtime: ToolRuntime) -> Command | str:
        hops = runtime.state.get("hops", 0)
        if hops >= limit:                  # no ping-pong (42.5)
            return "No more transfers now: answer the customer."
        kept = runtime.state["messages"][:-1]  # not the call
        return Command(goto=to, graph=Command.PARENT, update={
            "active": to, "hops": hops + 1, "messages": kept})
    return transfer


def handoffs(shop=None, seed=None, limit=2):
    """44.1: desks pass the customer on; the last keeps them."""
    model = get_model(seed=seed)
    graph = StateGraph(Front)
    graph.add_node("turn", lambda state: {"hops": 0})
    for name in TEAMS:
        others = tuple(o for o in TEAMS if o != name)
        moves = [handoff(o, ABOUT[o], limit) for o in others]
        graph.add_node(name, desk(name, shop, model, moves,
                                  state_schema=HopState),
                       destinations=others)
        graph.add_edge(name, END)
    graph.add_edge(START, "turn")
    graph.add_conditional_edges(
        "turn", lambda state: state.get("active", "orders"),
        list(TEAMS))
    return graph.compile(checkpointer=InMemorySaver(),
                         name="handoffs")


DESIGNS = {"single": single, "supervisor": supervisor,
           "handoffs": handoffs, "router": router}
