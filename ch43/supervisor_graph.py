"""The same team as a graph: a supervisor routes, desks report."""
import operator
import os
from typing import Annotated, Literal

from langchain.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from larch.models import get_model, scripted
from pydantic import BaseModel, Field

from ch43.team import ABOUT, BOSS, TEAMS, pick, specialist


class Route(BaseModel):
    """The supervisor's decision: which desk next, what task."""
    next: Literal["orders", "money", "catalog", "FINISH"]
    task: str = Field(description="The request for that desk, "
                      "with the order id and the email")

class Desk(MessagesState):
    task: str                                 # what goes down
    rounds: Annotated[int, operator.add]      # desks asked so far

def supervisor_node(router, limit=3):
    def supervisor(state: Desk) -> Command:
        if state.get("rounds", 0) >= limit:   # a limit in code
            return Command(goto=END)
        route = router.invoke([SystemMessage(ROUTER),
                               *state["messages"]])
        if route.next == "FINISH":
            return Command(goto=END)
        return Command(goto=route.next,
                       update={"task": route.task, "rounds": 1})
    return supervisor

def desk_node(agent):
    def desk(state: Desk) -> dict:       # task in, answer out
        ask = HumanMessage(state["task"])
        out = agent.invoke({"messages": [ask]})
        return {"messages": [out["messages"][-1]]}   # last only
    return desk

def build(shop=None, seed=None, limit=3, router=None):
    """The supervisor as a StateGraph over the three desks."""
    model = get_model(seed=seed)              # the desks' model
    router = router or router_model(seed)     # the supervisor's
    router = router.with_structured_output(Route)
    graph = StateGraph(Desk)
    graph.add_node("supervisor", supervisor_node(router, limit),
                   destinations=(*TEAMS, END))
    for name in TEAMS:
        agent = specialist(name, shop, model)
        graph.add_node(name, desk_node(agent))
        graph.add_edge(name, "supervisor")     # back to the boss
    graph.add_edge(START, "supervisor")
    return graph.compile(name="supervisor_graph")


ROUTER = (BOSS + " Desks: " + " ".join(ABOUT.values())
          + " Choose FINISH once a desk has answered.")

def route_rule(turn):
    """A rule in place of the router's model (as supervise)."""
    if turn.messages[-1].type == "ai":        # a desk answered
        return {"next": "FINISH", "task": ""}
    said = " ".join(m.text for m in turn.messages
                    if m.type == "human")
    return {"next": pick(said, ABOUT), "task": said}

def router_model(seed=None):
    """The reader's model if LARCH_MODEL is set, else the rule."""
    if os.environ.get("LARCH_MODEL"):
        return get_model(seed=seed)
    return scripted(route_rule, loop=True)
